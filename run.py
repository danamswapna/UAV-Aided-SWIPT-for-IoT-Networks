import os
import subprocess
import sys
import json 

project_dir = os.path.dirname(os.path.abspath(__file__))
main_script = os.path.join(project_dir, "main.py")

if not os.path.exists(main_script):
    print("Error: main.py not found in", project_dir)
    sys.exit(1)

print("Running simulation (UAV Self-Awareness Model)...")


result = subprocess.run(
    [sys.executable, main_script], 
    capture_output=True, 
    text=True
)

if result.returncode != 0:
    print("\n--- Simulation CRASHED ---")
    print("Main script exited with error code:", result.returncode)
    print("Error Output (stderr):\n", result.stderr)
    print("Standard Output (stdout):\n", result.stdout)
    print("\nCheck if pandas and scikit-learn are installed: pip install pandas scikit-learn")
    sys.exit(1)


print("\n--- Simulation Summary ---")
print(result.stdout)


outputs_dir = os.path.join(project_dir, "outputs")
traj_path = os.path.join(outputs_dir, "trajectory.png")
node_path = os.path.join(outputs_dir, "node_locations.png") 

if os.path.exists(outputs_dir):
    print("\nAttempting to open output graphs...")
    try:
       
        files_to_open = [traj_path, node_path] # Opening the two required graphs

        for file_path in files_to_open:
            if os.path.exists(file_path):
                if sys.platform.startswith("win"):
                    os.startfile(file_path)
                elif sys.platform == "darwin":
                    subprocess.run(["open", file_path])
                else:
                    subprocess.run(["xdg-open", file_path])
                    
    except Exception as e:
        print("Could not open graph files automatically:", e)
else:
    print("No outputs folder found.")