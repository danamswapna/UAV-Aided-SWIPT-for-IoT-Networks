import json, os, random
import numpy as np
import matplotlib.pyplot as plt
from uav_swipt import set_seed, db_to_lin, simulate, path_loss_linear, shannon_rate 
import time 
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, fbeta_score
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, Normalize

def gen_topology(cfg):
    seed = cfg['seed']
    set_seed(seed)
    
    nodes = []
    for i in range(cfg['num_nodes']):
        x = np.random.uniform(0, cfg['area_size'])
        y = np.random.uniform(0, cfg['area_size'])
        deadline = np.random.randint(cfg['deadline_slots'][0], cfg['deadline_slots'][1])
        Pmin = np.random.uniform(cfg['pmin_W'][0], cfg['pmin_W'][1])
        nodes.append({'id': i, 'x': x, 'y': y, 'deadline': deadline, 'Pmin': Pmin, 'served': False})
    return nodes

def calculate_metrics(nodes, state):
    H = state['H']
    alpha = state['alpha']
    g0 = state['g0']
    Ptx = state['P_tx_W']
    eta = state['eta_eh']
    rho = state['rho_info']
    N0 = state['noise_power_W']
    Rmin = state['min_rate_bps']
    B = state['B_hz']

    y_true = []
    for node in nodes:
        # Check feasibility assuming hover distance
        G, d = path_loss_linear(H, 0.0, 0.0, alpha, g0)
        P_rx = Ptx * G
        
        P_eh = eta * (1.0 - rho) * P_rx
        snr = (rho * P_rx) / N0
        rate = shannon_rate(B, snr)

        is_feasible = (P_eh >= node['Pmin']) and (rate >= Rmin) and (node['deadline'] > 0)
        y_true.append(1 if is_feasible else 0)

    y_pred = [1 if node['served'] else 0 for node in nodes]
    
    metrics = {}
    metrics['Accuracy'] = accuracy_score(y_true, y_pred)
    metrics['Precision'] = precision_score(y_true, y_pred, zero_division=0)
    metrics['Recall'] = recall_score(y_true, y_pred, zero_division=0)
    metrics['F2 Score'] = fbeta_score(y_true, y_pred, beta=2, zero_division=0)
    
    return metrics

def plot_node_locations(nodes, state, outputs_path):
    """
    Graph 1: Plots only the initial locations of the nodes and the UAV Home Base.
    """
    plt.figure(figsize=(12, 12)) 
    all_nodes = np.array([[n['x'], n['y']] for n in nodes])
    
    # Start and End are the same Home Base location
    base_pos = np.array(state['end']) 

    # Plot initial node locations (Blue X for Unserved/Initial)
    if all_nodes.size > 0:
        plt.scatter(all_nodes[:, 0], all_nodes[:, 1], 
                    c='blue', marker='x', s=100, label='Sensor Node Locations (Blue X)', alpha=0.7)
        
        # Add labels for nodes
        for i, node in enumerate(nodes):
            plt.annotate(f"N{i}", (node['x']+5, node['y']+5), fontsize=9)
    
    # Plot Home Base (Single Red X for Start and End)
    plt.scatter(base_pos[0], base_pos[1], c='red', marker='X', s=350, label='Home Base (Red X)', linewidths=3, zorder=5)

    plt.title('Graph 1: Initial Sensor Node Deployment and UAV Home Base Location')
    plt.xlabel('X Coordinate (m)')
    plt.ylabel('Y Coordinate (m)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.savefig(os.path.join(outputs_path, "node_locations.png")) 
    plt.close()


def plot_trajectory(traj, served_log, nodes, state, outputs_path, rtb_start_slot):
    """
    Graph 2: Plots the UAV's 2D trajectory with a Purple -> Orange time-based color gradient.
    """
    plt.figure(figsize=(12, 12)) 
    
    # --- Node Plotting (Served/Unserved) ---
    served_coords = []
    unserved_coords = []
    
    for i, node in enumerate(nodes):
        x, y = node['x'], node['y']
        
        if node['served']:
            served_coords.append([x, y])
        else:
            unserved_coords.append([x, y])

    # Plot Unserved Nodes (Blue X 'x')
    if unserved_coords:
        unserved_coords = np.array(unserved_coords)
        plt.scatter(unserved_coords[:, 0], unserved_coords[:, 1], 
                    c='blue', marker='x', s=100, linewidths=1.5, label='Unserved Nodes (Blue X)', zorder=3)
        
    # Plot Served Nodes (Green Circle 'o')
    if served_coords:
        served_coords = np.array(served_coords)
        plt.scatter(served_coords[:, 0], served_coords[:, 1], 
                    c='green', marker='o', s=150, edgecolors='black', linewidths=1.0, label='Served Nodes (Green Circle)', zorder=4)

    # --- Trajectory Plotting with Color Gradient ---
    traj_2d = traj[:, :2]
    points = traj_2d.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    
    # 1. Custom Colormap (Purple -> Orange)
    colors = [(0.5, 0.1, 0.7), (1.0, 0.6, 0.0)] # Purple (RGB) to Orange (RGB)
    cmap_name = 'PurpleToOrange'
    custom_cmap = LinearSegmentedColormap.from_list(cmap_name, colors, N=256)

    # 2. Color mapping based on time
    n_slots = len(traj_2d)
    dists = np.linspace(0, n_slots - 1, n_slots) 
    
    # Create the LineCollection
    lc = LineCollection(segments, cmap=custom_cmap, norm=plt.Normalize(0, n_slots - 1))
    lc.set_array(dists[:-1])
    lc.set_linewidth(3.5)
    
    line = plt.gca().add_collection(lc)
    
    # Create a colorbar for the trajectory time
    cbar = plt.colorbar(line, ax=plt.gca())
    cbar.set_label('Time Slot Index (Purple $\\rightarrow$ Orange = Earlier $\\rightarrow$ Later)', rotation=270, labelpad=20)
    
    # --- Plot Start and End Markers (Single Red X) ---
    home_base_pos = np.array(state['end']) 
    
    # Ensure the Home Base marker is plotted exactly once and is prominent
    plt.scatter(home_base_pos[0], home_base_pos[1], c='red', marker='X', s=350, 
                edgecolors='black', linewidths=3.0, label='Home Base (Red X)', zorder=7)

    
    plt.title('Graph 2: UAV Trajectory with Time Progression and Node Service Status')
    plt.xlabel('X Coordinate (m)')
    plt.ylabel('Y Coordinate (m)')
    
    # Clean up legend (remove LineCollection default label)
    handles, labels = plt.gca().get_legend_handles_labels()
    unique = {}
    for h, l in zip(handles, labels):
        # Filter out LineCollection default label and ensure unique labels are kept
        if 'LineCollection' not in l and l not in unique:
            unique[l] = h
    
    plt.legend(unique.values(), unique.keys(), loc='best')

    plt.grid(True, linestyle=':', alpha=0.6)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.savefig(os.path.join(outputs_path, "trajectory.png"))
    plt.close()


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, "config.json")
    
    with open(config_path, "r") as f:
        cfg = json.load(f)

    # Setting Battery and Power parameters
    cfg['max_battery'] = 3000.0  
    cfg['P_flight_W'] = 10.0
    cfg['P_tx_cost_W'] = 5.0

    outputs_path = os.path.join(script_dir, "outputs")
    os.makedirs(outputs_path, exist_ok=True)

    nodes = gen_topology(cfg)

    # Use the configured end position as the fixed 2D Home Base location (Start/End)
    home_base_2d = cfg['end'] 
    
    state = {
        't': 0,
        'pos': home_base_2d,       # UAV starts at Home Base
        'H': cfg['H'],
        'alpha': cfg['alpha'],
        'g0': db_to_lin(cfg['ch_power_gain_dB']),
        'P_tx_W': cfg['P_tx_W'],
        'eta_eh': cfg['eta_eh'],
        'rho_info': cfg['rho_info'],
        'noise_power_W': cfg['noise_power_W'],
        'min_rate_bps': cfg['min_rate_bps'],
        'B_hz': 200e3,
        'N_slots': cfg['N_slots'],
        'dt': cfg['dt'],
        'v_max': cfg['v_max'],
        'nodes': nodes,
        'start': home_base_2d,     # Start is Home Base
        'end': home_base_2d,       # End/Return is Home Base
        'serve_radius': 30.0,
        
        'battery': cfg['max_battery'],
        'max_battery': cfg['max_battery'],
        'P_flight_W': cfg['P_flight_W'],
        'P_tx_cost_W': cfg['P_tx_cost_W'],
    }

    # Plot node locations before simulation starts
    plot_node_locations(nodes, state, outputs_path)

    
    print("\n--- Initial Randomized Dataset ---")
    data_df = pd.DataFrame([{'id': n['id'], 'x': f"{n['x']:.2f}", 'y': f"{n['y']:.2f}", 'deadline': n['deadline'], 'Pmin (uW)': f"{n['Pmin']*1e6:.2f}"} for n in nodes])
    print(data_df.to_string(index=False))
    print("-" * 40)
    print(f"UAV Max Battery: {state['max_battery']:.1f} J | Energy Cost/s: {state['P_flight_W'] + state['P_tx_cost_W']:.1f} W")
    print(f"UAV Home Base (Start/End): X={state['end'][0]:.1f}, Y={state['end'][1]:.1f}, H={state['H']:.1f} m")
    print("-" * 40)

    # The simulate function now returns 4 values
    traj, served_log, uav_log, rtb_start_slot = simulate(state)

    served_frac = sum(1 for n in nodes if n['served']) / len(nodes)

    
    metrics = calculate_metrics(nodes, state)

    # Plot the trajectory after simulation finishes
    plot_trajectory(traj, served_log, nodes, state, outputs_path, rtb_start_slot)
    
    print("\n--- Simulation Results ---")
    
    print(f"Mission Stop Reason: {state['stop_reason']}")
    print(f"RTB Commanded at Slot: {rtb_start_slot}")
    print(f"Final Served: {int(sum(1 for n in nodes if n['served']))}/{len(nodes)} ({served_frac*100:.1f}%)")
    print(f"Final Battery Remaining: {state['battery']:.2f} J")
    print("\n--- Classification Metrics (vs. Feasibility) ---")
    print(f"Accuracy:  {metrics['Accuracy']:.4f}")
    print(f"Precision: {metrics['Precision']:.4f}")
    print(f"Recall:    {metrics['Recall']:.4f}")
    print(f"F2 Score:  {metrics['F2 Score']:.4f}")

if __name__ == "__main__":
    main()