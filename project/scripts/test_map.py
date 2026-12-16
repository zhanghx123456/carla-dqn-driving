import sys
import os

carla_path = os.getenv('CARLA_EGG_PATH', '')
if os.path.exists(carla_path):
    sys.path.append(carla_path)

import carla
import matplotlib.pyplot as plt

def test():
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    carla_map = world.get_map()
    topology = carla_map.get_topology()
    
    print(f"Loaded map: {carla_map.name}")
    print(f"Topology segments: {len(topology)}")
    
    plt.figure(figsize=(10, 10))
    for segment in topology:
        x1, y1 = segment[0].transform.location.x, segment[0].transform.location.y
        x2, y2 = segment[1].transform.location.x, segment[1].transform.location.y
        plt.plot([x1, x2], [y1, y2], color='gray', linestyle='-', alpha=0.5)
        
    plt.title(f"CARLA Map Topology: {carla_map.name.split('/')[-1]}")
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    
    # Save a preview of the map
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/map_topology_preview.png', dpi=150)
    print("Map topology rendering test complete! Preview saved to results/map_topology_preview.png")

if __name__ == "__main__":
    test()
