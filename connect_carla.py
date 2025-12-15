import carla

def main():
    try:
        client = carla.Client('localhost', 2000)
        client.set_timeout(10.0)
        world = client.get_world()

        print("✅ Connected to CARLA successfully!")
        print("Current map:", world.get_map().name)
    except Exception as e:
        print("❌ Connection failed:", e)

if __name__ == "__main__":
    main()
