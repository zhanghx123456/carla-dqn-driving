"""Synchronous closed-loop CARLA scenario, no ego autopilot."""
import sys, math, queue, csv, time, json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import numpy as np, cv2, yaml, carla, torch
from agents.navigation.global_route_planner import GlobalRoutePlanner
from src.environment.carla_env import CarlaEnv
from src.control.pid_controller import VehicleController
from src.planning.global_planner import AStarPlanner
from src.perception.object_detection import ObjectDetector
from src.perception.point_cloud import PointCloudProcessor
from src.training.dqn_agent import DQNAgent

def frame(q, n):
    while True:
        item=q.get(timeout=6)
        if item.frame==n:return item
        if item.frame>n:raise RuntimeError(f'missing frame {n}')

def fuse(points, image, boxes, fov, points_pose):
    # Transform actual lidar returns into the camera frame. CARLA axes X forward, Y right, Z up.
    xyz=points[(points[:,0]>2.5)&(points[:,0]<35)&(points[:,2]>-1.65)&(points[:,2]<.4)]
    xyz=PointCloudProcessor(voxel_size=.15).voxel_downsample(xyz)
    near=xyz[np.abs(xyz[:,1])<1.25]
    distance=float(np.partition(near[:,0],2)[2]) if len(near)>=3 else 99.
    if len(near)<3:return distance,99.
    transform=np.array(image.transform.get_inverse_matrix())@np.array(points_pose.get_matrix())
    x,y,z=(near@transform[:3,:3].T+transform[:3,3]).T
    f=image.width/(2*math.tan(math.radians(fov/2)))
    u=image.width/2+f*y/x
    v=image.height/2-f*z/x
    matched=99.
    for det in boxes:
        if det.class_id not in (0,1,2,3,5,7):continue
        l,t,r,b=det.bbox
        hits=near[(x>0)&(u>=l)&(u<=r)&(v>=t)&(v<=b),0]
        if len(hits)>=3:matched=min(matched,float(np.percentile(hits,15)))
    return distance,matched

def policy(distance,matched,action,remaining):
    cruise=(5.5,4.,4.6,4.6,5.)[action]
    # ego swept corridor, 1 m rows, 0.5 m offsets; a full-width obstruction closes the lane
    grid=np.zeros((10,3),np.uint8)
    blocking=min(distance,matched-2)
    if blocking<10.5:grid[max(1,int(blocking)-1),:]=1
    path=AStarPlanner(grid).plan((0,1),(9,1))
    if path is None:return 0.,'blocked'
    cap=min(5.5,max(0.,(distance-9)*.85),max(0.,(matched-11)*.65),max(0.,remaining-1))
    return min(cruise,cap),'follow' if cap<cruise else 'cruise'

def run():
    out=root/'results'/'integrated'/time.strftime('%Y%m%d-%H%M%S')
    out.mkdir(parents=True)
    print('Results:',out)
    model=root/'models/dqn_best.pth'
    if not model.exists():model=root.parent/'trial/models/dqn_best.pth'
    cfg=yaml.safe_load(Path('config/training_config.yaml').read_text(encoding='utf8'))['dqn']
    agent=DQNAgent(16391,5,cfg)
    agent.load(str(model));agent.q_network.eval()
    detector=ObjectDetector(confidence=.25);detector.load_model()
    if detector.model is None:raise RuntimeError('YOLO missing')
    print('Weights',model,'updates',agent.train_step)
    env=CarlaEnv()
    lead=None
    try:
        env._connect_carla()
        world=env.world
        planner=GlobalRoutePlanner(env.map,1.)
        for index,spawn in enumerate(env.map.get_spawn_points()):
            start=env.map.get_waypoint(spawn.location)
            ahead=start.next(55.)
            if len(ahead)!=1:continue
            end=ahead[0]
            if abs(end.transform.location.z-spawn.location.z)>1:continue
            route=planner.trace_route(spawn.location,end.transform.location)
            if not 52<=len(route)<=59:continue
            if any(w.is_junction or math.cos(math.radians(w.transform.rotation.yaw-start.transform.rotation.yaw))<.999 for w,_ in route):continue
            if max(a[0].transform.location.distance(b[0].transform.location) for a,b in zip(route,route[1:]))>2:continue
            break
        else:raise RuntimeError('No straight test lane')
        print('Selected spawn',index)
        env.config['vehicle']['spawn_point']=index
        env._spawn_vehicle()
        ego=env.vehicle
        for _ in range(12):world.tick()
        env.goal_point=end.transform.location
        way=[wp.transform.location for wp,_ in route]
        print('A* waypoints',len(way))
        print('Origin',ego.get_location(),'route',way[0],way[24],way[-1])
        pose=way[24]
        tr=route[24][0].transform
        tr.location=pose+carla.Location(z=.45)
        lead=world.spawn_actor(world.get_blueprint_library().find('vehicle.tesla.model3'),tr)
        lead.apply_control(carla.VehicleControl(hand_brake=True))
        cam,laser=queue.Queue(),queue.Queue()
        env._on_lidar_data=laser.put
        env._setup_sensors()
        env.sensors['camera'].listen(cam.put)
        pid=VehicleController()
        seen=braked=resumed=streak=influence=0
        origin=ego.get_location()
        stop=None
        with (out/'frames.csv').open('w',newline='') as log:
            writer=csv.writer(log)
            writer.writerow('frame boxes points range fused action target_mps speed_mps throttle brake steer state remaining'.split())
            for i in range(650):
                n=world.tick()
                im=frame(cam,n);scan=frame(laser,n)
                pts=np.frombuffer(scan.raw_data,np.float32).reshape(-1,4)[:,:3]
                if not len(pts):raise RuntimeError('empty LiDAR')
                env._lidar_points=pts
                bgr=np.frombuffer(im.raw_data,np.uint8).reshape(im.height,im.width,4)[:,:,:3].copy()
                if i in (10,80,160):cv2.imwrite(str(out/f'view{i}.jpg'),bgr)
                boxes=detector.detect(bgr)
                d,m=fuse(pts,im,boxes,env.config['sensors']['camera']['fov'],scan.transform)
                if m<35:
                    if not seen:cv2.imwrite(str(out/'detection.jpg'),detector.draw_detections(bgr,boxes))
                    seen+=1
                tf=ego.get_transform();pos=tf.location
                speed=ego.get_velocity().length()
                world.get_spectator().set_transform(carla.Transform(pos-tf.get_forward_vector()*7+carla.Location(z=4),carla.Rotation(pitch=-18,yaw=tf.rotation.yaw)))
                remaining=pos.distance(env.goal_point)
                if env.collision_detected:raise RuntimeError('collision')
                with torch.no_grad():action=agent.select_action(env._get_observation(),evaluate=True)
                target,state=policy(d,m,action,remaining)
                influence+=int(target<policy(d,99,action,remaining)[0])
                idx=min(range(len(way)),key=lambda k:pos.distance(way[k]))
                goal=way[min(idx+6,len(way)-1)]
                throttle,brake,steer=pid.compute_control(np.array([goal.x,goal.y]),np.array([pos.x,pos.y]),math.radians(tf.rotation.yaw),speed,target,.05)
                if target==0 or remaining<2.5:
                    throttle,brake=0.,.85
                    pid.reset()
                ego.apply_control(carla.VehicleControl(throttle=float(min(.55,throttle)),brake=float(brake),steer=float(np.clip(steer,-.35,.35))))
                writer.writerow([n,len(boxes),len(pts),d,m,action,target,speed,throttle,brake,steer,state,remaining])
                if i%20==0:
                    print(i,state,'distance %.1f matched %.1f speed %.2f goal %.1f DQN %d'%(d,m,speed,remaining,action));log.flush()
                if lead is not None:
                    streak=streak+1 if speed<.15 and d<13 else 0
                    if streak>=20 and seen and m<14:
                        stop=pos; braked=1
                        print('Stopped. Removing test obstacle.')
                        lead.destroy();lead=None
                elif speed>1 and pos.distance(stop)>3:resumed=1
                if remaining<2.5 and speed<.15:break
            summary=dict(frames=i+1,matched=seen,vision_changed_target=influence,stopped=braked,resumed=resumed,
                         displacement=origin.distance(pos),goal_error=remaining,collision=env.collision_detected,
                         checkpoint=str(model),updates=agent.train_step,waypoints=len(way))
            print(summary)
            (out/'summary.json').write_text(json.dumps(summary,indent=2))
            if not (seen and influence and braked and resumed and remaining<2.5 and speed<.15 and not env.collision_detected):
                raise RuntimeError('scenario criteria not met')
    finally:
        if lead is not None and lead.is_alive:lead.destroy()
        env.close()
if __name__=='__main__':run()



