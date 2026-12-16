"""Inspect all vehicles in CARLA and see why they are stopped"""
import sys
import os

carla_path = os.getenv('CARLA_EGG_PATH', '')
if os.path.exists(carla_path):
    sys.path.append(carla_path)

import carla

def inspect():
    try:
        client = carla.Client('localhost', 2000)
        client.set_timeout(10.0)
        world = client.get_world()
        
        actors = world.get_actors()
        vehicles = actors.filter('vehicle.*')
        
        print(f"--- Traffic Inspection Report ({len(vehicles)} vehicles total) ---")
        
        for v in vehicles:
            loc = v.get_location()
            vel = v.get_velocity()
            speed = (vel.x**2 + vel.y**2 + vel.z**2) ** 0.5
            
            # Check if at traffic light
            is_at_light = v.is_at_traffic_light()
            light_state = "N/A"
            if is_at_light:
                tl = v.get_traffic_light()
                if tl is not None:
                    light_state = str(tl.get_state())
            
            print(f"Vehicle ID {v.id:5d} ({v.type_id:25s}): Speed={speed:4.1f} m/s | At Light={str(is_at_light):5s} | Light State={light_state} | Pos=({loc.x:.1f}, {loc.y:.1f})")
            
    except Exception as e:
        print(f"Error during inspection: {e}")

if __name__ == "__main__":
    inspect()
