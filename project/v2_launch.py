from pathlib import Path
import os,sys,socket,time,subprocess as sp,shutil
base=Path(__file__).resolve().parent
os.chdir(base)
from src.config import CARLA_SIM_PATH
os.environ.update(PYTHONUTF8='1',PYTHONUNBUFFERED='1',PYTHONNOUSERSITE='1',PYTHONPATH=str(Path(CARLA_SIM_PATH).parent/'PythonAPI/carla'))
import carla
mode=sys.argv[1] if len(sys.argv)>1 else 'drive'
server=Path(CARLA_SIM_PATH).parent/'CarlaUE4/Binaries/Win64/CarlaUE4-Win64-Shipping.exe'
children=[]
def start(*args, cwd=base):
    child=sp.Popen(args,cwd=cwd)
    children.append(child)
    return child
def run():
    if mode in ('demo','eval') and not Path('results/speed_v2/current.pth').exists():
        sys.exit('请先训练并生成 results/speed_v2/current.pth')
    for port in (2000,2001,2002,8005):
        with socket.socket() as s:
            try:s.bind(('127.0.0.1',port))
            except OSError:sys.exit(f'端口 {port} 已占用。请先关闭其他仿真实例。')
    if mode in ('train','resume'):
        Path('runs/speed_v2/pause').unlink(missing_ok=True)
    sim=start(str(server),'-windowed','-ResX=800','-ResY=600','-quality-level=Low','-nosound','-carla-rpc-port=2000',cwd=server.parent)
    print('等待 CARLA 加载，按 Ctrl+C 结束。')
    for _ in range(90):
        if sim.poll() is not None:raise RuntimeError(f'CARLA exited {sim.returncode}')
        time.sleep(2)
        with socket.socket() as s:
            s.settimeout(.4)
            if s.connect_ex(('127.0.0.1',2000))==0:break
    else:raise TimeoutError('CARLA 启动超时')
    client=carla.Client('127.0.0.1',2000)
    client.set_timeout(60)
    world=client.get_world()
    if not world.get_map().name.endswith('/Town10HD_Opt'):
        print('Using server default map')
    print('Server',client.get_server_version(),world.get_map().name,flush=True)
    if mode in ('drive','check'):
        if '--autopilot' in sys.argv: os.environ['CARLA_AUTO']='1'
        start(sys.executable,'simulation.py',*sys.argv[2:])
        start(sys.executable,'show_map.py')
        until=time.time()+60
        while all(x.poll() is None for x in children):
            time.sleep(1)
            if mode=='check':
                cars=world.get_actors().filter('vehicle.tesla.model3')
                if cars:
                    v=cars[0]
                    origin=v.get_location()
                    time.sleep(15)
                    print('Displacement (m)',origin.distance(v.get_location()))
                    print('EGO',v.id,'vehicles',len(world.get_actors().filter('vehicle.*')),flush=True)
                    if all(x.poll() is None for x in children):return
                if time.time()>until:raise TimeoutError('ego')
        if mode=='check' or any(x.poll() not in (None,0) for x in children):raise RuntimeError('仿真已中断，请查看上方日志')
    else:
        cwd=base
        if mode=='smoke':
            sp.run([sys.executable,'-m','pytest','-q'],check=True)
            cwd=base.parent/'trial'
            shutil.copytree('config',cwd/'config',dirs_exist_ok=True)
            os.environ['CARLA_SMOKE']='1'
        if mode=='trial':
            cwd=base.parent/'trial'
            os.environ['MPLBACKEND']='Agg'
        name={'train':'speed_v2','resume':'speed_v2','eval':'speed_v2','demo':'speed_v2','integrated':'integrated','trial':'demo','smoke':'train_dqn','evaluate':'evaluate'}[mode]
        proc=start(sys.executable,str(base/'scripts'/f'{name}.py'),mode,cwd=cwd)
        while proc.poll() is None:
            if sim.poll() is not None:raise RuntimeError('CARLA closed')
            time.sleep(1)
        sys.exit(proc.returncode)
try:run()
except KeyboardInterrupt:pass
finally:
    for child in reversed(children):
        if child.poll() is None:child.terminate()
        child.wait(timeout=15)







