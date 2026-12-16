"""Longitudinal D3QN. Training, validation and playback share the same step."""
from integrated import (root,carla,np,torch,math,queue,Path,frame,fuse,CarlaEnv,
    VehicleController,GlobalRoutePlanner,ObjectDetector,DQNAgent)
from src.training.replay_buffer import PrioritizedReplayBuffer
from torch.utils.tensorboard import SummaryWriter
import sys,os,random,time,json,statistics
out=root/'results'/'speed_v1'
cfg=dict(hidden_dim=128,learning_rate=.0003,gamma=.99,batch_size=32,
         epsilon_start=1.,epsilon_end=.05,epsilon_decay=.977,max_episodes=300,
         use_soft_update=True,tau=.005,grad_clip=1.)
speeds=(0.,2.,3.5,4.5,5.5)
def limit(d,m,left):
    gap=min(d,m-2)
    return min(5.5,max(0.,(gap-10)*.95),max(0.,left-1.8)) if gap>10.5 and left>2.5 else 0.
def reward(progress,v,cap,ask,off,change):
    # Matching a required stop is never treated as idling.
    return (2*progress-.04*abs(v-cap)-.12*abs(ask-cap)-.08*off
            -.025*abs(change)-(.25 if v<.2 and cap>2 else 0))
def build_routes(env):
    planner=GlobalRoutePlanner(env.map,1.)
    routes=[]
    for i,sp in enumerate(env.map.get_spawn_points()):
        wp=env.map.get_waypoint(sp.location)
        for length in (55,45,35):
            ends=wp.next(float(length))
            if len(ends)!=1:continue
            if abs(ends[0].transform.location.z-sp.location.z)>1:continue
            path=planner.trace_route(sp.location,ends[0].transform.location)
            if abs(len(path)-length)>4:continue
            if any(p.is_junction or math.cos(math.radians(p.transform.rotation.yaw-wp.transform.rotation.yaw))<.999 for p,_ in path):continue
            if any(a[0].transform.location.distance(b[0].transform.location)>2 for a,b in zip(path,path[1:])):continue
            if any(sp.location.distance(t[0].location)<15 for _,t in routes):continue
            routes.append((i,[p.transform for p,_ in path]))
            break
        if len(routes)>=12:break
    print('A* routes',[(i,len(r)) for i,r in routes])
    if len(routes)<2:raise RuntimeError('need separate validation route')
    return routes

def setup(env,route,obstacle):
    index,way=route
    env.collision_detected=False
    env.config['vehicle']['spawn_point']=index
    env._spawn_vehicle()
    w=env.world
    for _ in range(12):w.tick()
    if env.vehicle.get_location().distance(way[0].location)>3:raise RuntimeError('spawn mismatch')
    if obstacle:
        pose=way[obstacle]
        lead=w.spawn_actor(w.get_blueprint_library().find('vehicle.tesla.model3'),
                           carla.Transform(pose.location+carla.Location(z=.45),pose.rotation))
        env.background_vehicles.append(lead)
        lead.apply_control(carla.VehicleControl(hand_brake=True))
    cam,laser=queue.Queue(),queue.Queue()
    env._on_lidar_data=laser.put
    env._setup_sensors()
    env.sensors['camera'].listen(cam.put)
    return cam,laser

def episode(env,route,obstacle,agent,det,buf=None,preview=False):
    w=env.world
    way=route[1]
    cam,laser=setup(env,route,obstacle)
    car=env.vehicle
    pid=VehicleController()
    losses=[];hist=[0]*5
    last=None;prev_cmd=0.;total=0.;count=overrides=seen=wait=0
    prior_gap=35.; min_gap=99.;prev_control=0.;released=False
    for tick in range(601):
        n=w.tick()
        im=frame(cam,n);scan=frame(laser,n)
        tf=car.get_transform();p=tf.location
        if preview:
            w.get_spectator().set_transform(carla.Transform(p-tf.get_forward_vector()*7+carla.Location(z=4),carla.Rotation(pitch=-18,yaw=tf.rotation.yaw)))
        if tick%4 and not env.collision_detected:continue
        pts=np.frombuffer(scan.raw_data,np.float32).reshape(-1,4)[:,:3]
        if not len(pts):raise RuntimeError('empty lidar')
        img=np.frombuffer(im.raw_data,np.uint8).reshape(im.height,im.width,4)[:,:,:3].copy()
        boxes=det.detect(img)
        d,m=fuse(pts,im,boxes,90,scan.transform)
        seen+=int(m<35)
        gap=min(35.,d,m-2)
        min_gap=min(min_gap,d)
        speed=car.get_velocity().length()
        j=min(range(len(way)),key=lambda k:p.distance(way[k].location))
        to=p-way[j].location
        right=way[j].get_right_vector()
        off=abs(to.x*right.x+to.y*right.y)
        left=p.distance(way[-1].location)
        cap=limit(d,m,left)
        state=np.array([speed/6,gap/35,min(1,left/60),np.clip((prior_gap-gap)/3,-1,1),
                        float(m<35),prev_cmd/5.5,off/2,cap/5.5],np.float32)
        prior_gap=gap
        status=('collision' if env.collision_detected else 'offroad' if off>1.8 else
                'goal' if left<=2.5 and speed<.2 and not env.background_vehicles else
                'timeout' if tick>=600 else '')
        if last is not None:
            old,a,oldleft,oldcap,change=last
            r=reward(oldleft-left,speed,oldcap,speeds[a],off,change)
            r+=dict(goal=100,collision=-200,offroad=-100,timeout=-20).get(status,0)
            total+=r
            if buf is not None:
                buf.push(old,a,r,state,float(bool(status)))
                if len(buf)>=256:
                    batch=buf.sample(32)
                    loss,td=agent.update_per(batch)
                    if not math.isfinite(loss):raise ValueError('invalid loss')
                    buf.update_priorities(batch[5],td)
                    losses.append(loss)
        if status:break
        if env.background_vehicles:
            wait=wait+1 if speed<.2 and d<14 else 0
            if wait>=5:
                env.background_vehicles.pop().destroy()
                released=True
        action=agent.select_action(state,evaluate=buf is None)
        ask=speeds[action];cmd=min(ask,cap)
        hist[action]+=1;count+=1;overrides+=int(ask>cap+.05)
        dest=way[min(j+6,len(way)-1)].location
        t,b,s=pid.compute_control(np.array([dest.x,dest.y]),np.array([p.x,p.y]),math.radians(tf.rotation.yaw),speed,cmd,.2)
        if cmd<.1:t,b=0.,.85;pid.reset()
        t=float(np.clip(t,0,.55));b=float(np.clip(b,0,1))
        car.apply_control(carla.VehicleControl(throttle=t,brake=b,steer=float(np.clip(s,-.35,.35))))
        last=state,action,left,cap,(t-b)-prev_control
        prev_control=t-b;prev_cmd=cmd
    return dict(status=status,success=int(status=='goal'),collision=int(status=='collision'),
        reward=round(total,3),loss=float(np.mean(losses)) if losses else 0.,updates=len(losses),
        intervention=round(overrides/max(1,count),4),actions=hist,decisions=count,matched=seen,
        stopped=int(released),min_distance=min_gap,remaining=left,spawn=route[0],obstacle=obstacle)

def cleanup(env):
    for actor in [*env.sensors.values(),*env.background_vehicles,env.vehicle]:
        if actor and actor.is_alive:
            if getattr(actor,'is_listening',False):actor.stop()
            actor.destroy()
    env.vehicle=None;env.sensors={};env.background_vehicles=[]
    env.world.tick()

def checkpoint(agent,buf,ep,best,path):
    tmp=path.with_suffix('.tmp')
    torch.save(dict(config=cfg,speeds=speeds,episode=ep,best=best,buffer=buf,
        q_network=agent.q_network.state_dict(),target_network=agent.target_network.state_dict(),
        optimizer=agent.optimizer.state_dict(),scheduler=agent.scheduler.state_dict(),
        train_step=agent.train_step,epsilon=agent.epsilon,random=random.getstate(),
        numpy=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None),tmp)
    os.replace(tmp,path)
def restore(agent,path):
    x=torch.load(path,map_location='cpu')
    if x['config']!=cfg or x['speeds']!=speeds:raise ValueError('incompatible run')
    for key in ('q_network','target_network','optimizer','scheduler'):getattr(agent,key).load_state_dict(x[key])
    agent.train_step=x['train_step'];agent.epsilon=x['epsilon']
    random.setstate(x['random']);np.random.set_state(x['numpy']);torch.set_rng_state(x['torch_rng'])
    if x['cuda'] is not None:torch.cuda.set_rng_state(x['cuda'])
    return x['episode'],x['best'],x['buffer']

def preflight():
    import tempfile
    assert limit(8,99,40)==0 and limit(12,12,40)==0 and limit(99,99,40)==5.5
    assert reward(0,0,0,0,0,0)>reward(0,0,5,0,0,0)
    a=DQNAgent(8,5,cfg)
    b=PrioritizedReplayBuffer(10000)
    for i in range(256):b.push(np.random.rand(8),i%5,1.,np.random.rand(8),0.)
    before=next(a.q_network.parameters()).clone()
    batch=b.sample(32)
    loss,td=a.update_per(batch)
    b.update_priorities(batch[5],td)
    assert math.isfinite(loss) and not torch.equal(before,next(a.q_network.parameters()))
    a.step_scheduler()
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'test.pt'
        checkpoint(a,b,1,2.,p)
        other=DQNAgent(8,5,cfg)
        e,v,r=restore(other,p)
        assert (e,v,len(r),other.train_step)==(1,2.,256,1)
        assert all(torch.equal(x,y) for x,y in zip(a.q_network.parameters(),other.q_network.parameters()))
        other.update_per(r.sample(32))
        assert other.train_step==2
    print('Preflight passed:',a.device,'loss',loss,'resume OK')

def run(mode):
    global out
    (root/'runs').mkdir(exist_ok=True)
    # Keep published runs intact. Training and resume use a separate directory.
    local = root / 'runs' / out.name
    if mode in ('train','resume') or os.getenv('CARLA_LOCAL_RUN') == '1':
        out = local
    random.seed(241);np.random.seed(241);torch.manual_seed(241)
    out.mkdir(exist_ok=True,parents=True)
    agent=DQNAgent(8,5,cfg)
    latest=out/'latest.pt'
    start,best,buf=0,-1e9,PrioritizedReplayBuffer(10000,beta_frames=15000)
    train=mode in ('train','resume')
    if train and latest.exists():
        start,best,buf=restore(agent,latest)
    elif not train:
        agent.load(str(out/('best.pth' if (out/'best.pth').exists() else 'current.pth')))
    print('speed_v1',mode,'device',agent.device,'episode',start,'updates',agent.train_step)
    if train and start>=100:return
    det=ObjectDetector(confidence=.25);det.load_model()
    if det.model is None:raise RuntimeError('YOLO missing')
    env=CarlaEnv()
    writer=SummaryWriter(str(out/'events'),purge_step=start+1) if train else None
    try:
        env._connect_carla()
        routes=build_routes(env)
        held=routes[-1]
        def drive(route,obstacle,learn=False):
            try:return episode(env,route,obstacle,agent,det,buf if learn else None,not train)
            finally:cleanup(env)
        def validate(ep):
            rows=[drive(held,k) for k in ([22] if mode=='demo' else [0,19,23])]
            keys=['success','collision','intervention','reward']
            stats={k:statistics.mean(x[k] for x in rows) for k in keys}
            print('Validation',ep,stats)
            with ((out if train else root/'runs')/('validation.jsonl' if train else 'manual-v1.jsonl')).open('a') as f:print(json.dumps([ep,stats,rows]),file=f)
            if writer:
                for k,v in stats.items():writer.add_scalar('validation/'+k,v,ep)
            return 200*stats['success']-200*stats['collision']+stats['reward']-20*stats['intervention']
        if not train:return validate(agent.train_step)
        recent=[]
        for ep in range(start+1,101):
            if (out/'pause').exists():print('Paused at episode boundary');break
            t=time.monotonic()
            route=random.choice(routes[:-1])
            obstacle=0 if ep<=10 or (ep>30 and ep%4==0) else (22 if ep<=30 else random.randint(18,min(30,len(route[1])-7)))
            row=drive(route,obstacle,True)
            if row['updates']:agent.step_scheduler()
            recent.append(row['reward'])
            row.update(episode=ep,seconds=round(time.monotonic()-t,2),epsilon=agent.epsilon,
                       total_updates=agent.train_step,replay=len(buf),lr=agent.get_lr(),mean50=statistics.mean(recent[-50:]))
            print('Train',row)
            if ep%10==0:
                score=validate(ep)
                if score>best:
                    best=score
                    agent.save(str(out/'best.tmp'));os.replace(out/'best.tmp',out/'best.pth')
            checkpoint(agent,buf,ep,best,latest)
            agent.save(str(out/'current.tmp'));os.replace(out/'current.tmp',out/'current.pth')
            with (out/'train.jsonl').open('a') as f:print(json.dumps(row),file=f)
            for k,v in row.items():
                if isinstance(v,(float,int)):writer.add_scalar('train/'+k,v,ep)
            for k,v in enumerate(row['actions']):writer.add_scalar(f'action/{k}',v,ep)
            writer.flush()
        else:print('100 episodes complete. Review validation before extending.')
    finally:
        if writer:writer.close()
        env.close()
if __name__=='__main__':
    if sys.argv[1]=='check':preflight()
    else:run(sys.argv[1])
