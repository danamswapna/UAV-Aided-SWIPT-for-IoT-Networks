import math
import numpy as np
import random 
import time

def set_seed(seed):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)

def db_to_lin(db):
    return 10**(db/10.0)

def path_loss_linear(H, dx, dy, alpha, g0_lin):
    # H is the constant altitude (Z-component)
    d = np.sqrt(H**2 + dx**2 + dy**2)
    return g0_lin / (d**alpha), d

def shannon_rate(bandwidth_hz, snr_lin):
    return bandwidth_hz * np.log2(1.0 + snr_lin)

def calculate_energy_cost(dist, dt, P_flight_W, P_tx_cost_W, v_max):
    time_to_move = dist / v_max if dist > 0 else dt 
    P_total = P_flight_W + P_tx_cost_W 
    return P_total * time_to_move

def greedy_scheduler(state):
    now = state['t']
    pos = np.array(state['pos']) # 2D array [x, y]
    H = state['H']
    alpha = state['alpha']
    g0 = state['g0']
    Ptx = state['P_tx_W']
    eta = state['eta_eh']
    rho = state['rho_info']
    N0 = state['noise_power_W']
    Rmin = state['min_rate_bps']
    B = state['B_hz']
    nodes = state['nodes']
    
    Battery = state['battery']
    P_flight = state['P_flight_W']
    P_tx_cost = state['P_tx_cost_W']
    v_max = state['v_max']
    dt = state['dt']
    end_pos = state['end'] # 2D array [x, y]

    best_idx = None
    best_score = -1e9

    # (RTB) Check: Distance is 2D
    dist_to_end = np.linalg.norm(pos - np.array(end_pos))
    time_to_end = dist_to_end / v_max if v_max > 0 else state['N_slots'] * dt
    energy_for_rtb = (P_flight + P_tx_cost) * time_to_end 
    
    if Battery - energy_for_rtb < 0.1 * state['max_battery']: 
        return -2 # Signal to initiate RTB

    
    for i, node in enumerate(nodes):
        if node['served']:
            continue
        if now >= node['deadline']: # deadline is in time slots
            continue

        # Check Feasibility (assuming hover over the node)
        G, d_hover = path_loss_linear(H, 0.0, 0.0, alpha, g0)
        P_rx = Ptx * G
        P_eh = eta * (1.0 - rho) * P_rx
        snr = (rho * P_rx) / N0
        rate = shannon_rate(B, snr)

        feasible = (P_eh >= node['Pmin']) and (rate >= Rmin)
        if not feasible:
            continue

        dx = node['x'] - pos[0]
        dy = node['y'] - pos[1]
        
        slack_sec = node['deadline'] - now
        dist = np.hypot(dx, dy)
        
        energy_cost_to_serve = calculate_energy_cost(dist, dt, P_flight, P_tx_cost, v_max)
        
        # Check energy remaining after reaching node and returning from node (2D distance)
        remaining_battery_after_flight = Battery - energy_cost_to_serve
        dist_from_node_to_end = np.linalg.norm(np.array([node['x'], node['y']]) - np.array(end_pos)) 
        time_from_node_to_end = dist_from_node_to_end / v_max if v_max > 0 else 0
        energy_for_rtb_from_node = (P_flight + P_tx_cost) * time_from_node_to_end

        if remaining_battery_after_flight - energy_for_rtb_from_node < 0:
            continue 

        # ADVANCED SCORING FUNCTION
        urgency = 1.0 / (1.0 + slack_sec)
        tie_breaker = np.random.uniform(0, 0.0001) 
        score = (10.0 * urgency) - (0.001 * dist) - (50.0 * energy_cost_to_serve) + tie_breaker

        if score > best_score:
            best_score = score
            best_idx = i

    return best_idx

def move_towards(pos, target, v_max, dt, Battery, P_flight, P_tx_cost):
    vec = np.array(target) - np.array(pos) # All 2D vectors
    dist = np.linalg.norm(vec)
    max_step = v_max * dt
    
    if dist <= max_step:
        new_pos = list(target)
        step_dist = dist
    else:
        step = (vec / dist) * max_step
        new_pos = list(np.array(pos) + step)
        step_dist = max_step
        
    energy_consumed = calculate_energy_cost(step_dist, dt, P_flight, P_tx_cost, v_max)
    new_battery = Battery - energy_consumed
    
    if new_battery < 0:
        new_battery = 0 
        
    return new_pos, step_dist, new_battery


def simulate(state):
    # traj will store 2D positions: [x, y]
    UAV_log = [] 
    
    P_flight = state['P_flight_W']
    P_tx_cost = state['P_tx_cost_W']
    state['stop_reason'] = "" 
    state['is_returning'] = False 
    rtb_start_slot = -1 # Slot index when RTB was first triggered
    
    # Log initial state
    UAV_log.append({
        'pos': list(state['pos']), 
        'battery': state['battery'], 
        'is_returning': False
    })

    served_log = []
    nodes = state['nodes']
    traj = [list(state['pos'])] # Initial position

    for t in range(state['N_slots']):
        state['t'] = t
        
        # Check if battery is already depleted
        if state['battery'] <= 0:
            state['stop_reason'] = f"UAV ran out of battery at slot {t}."
            break

        target_idx = greedy_scheduler(state)
        
        # Decode the target index
        if state['is_returning'] or target_idx == -2: 
            target = state['end'] # 2D Home Base
            if not state['is_returning']: # First time RTB is triggered
                rtb_start_slot = t
            state['is_returning'] = True
        elif target_idx is None:
            target = state['end'] # Loiter/Return to Home Base if no target found
        else:
            target = [nodes[target_idx]['x'], nodes[target_idx]['y']] # Node X, Y

        new_pos, step_dist, new_battery = move_towards(
            state['pos'], target, state['v_max'], state['dt'], 
            state['battery'], P_flight, P_tx_cost
        )
        
        state['pos'] = new_pos
        state['battery'] = new_battery
        traj.append(list(new_pos))
        
        # Log current state
        UAV_log.append({
            'pos': list(new_pos), 
            'battery': new_battery, 
            'is_returning': state['is_returning']
        })
        
        # Check if UAV reached the base and is in RTB mode
        if state['is_returning']:
            dist_to_end = np.linalg.norm(np.array(state['pos']) - np.array(state['end']))
            if dist_to_end < state['serve_radius']: 
                state['stop_reason'] = f"UAV returned to base at slot {t}."
                break
        
        # --- Service Check ---
        for i, node in enumerate(nodes):
            if node['served']:
                continue
            dist_xy = np.hypot(node['x'] - state['pos'][0], node['y'] - state['pos'][1])
            
            if dist_xy <= state['serve_radius']:
                G, d = path_loss_linear(state['H'], node['x']-state['pos'][0], node['y']-state['pos'][1], state['alpha'], state['g0'])
                P_rx = state['P_tx_W'] * G
                
                P_eh = state['eta_eh'] * (1.0 - state['rho_info']) * P_rx
                snr = (state['rho_info'] * P_rx) / state['noise_power_W']
                rate = shannon_rate(state['B_hz'], snr)
                
                if P_eh >= node['Pmin'] and rate >= state['min_rate_bps']:
                    node['served'] = True
                    served_log.append({'t': t, 'node': i, 'pos': list(state['pos'])})
        
        if all(n['served'] for n in nodes):
            # If all served, initiate immediate return
            if not state['is_returning']:
                 rtb_start_slot = t
            state['is_returning'] = True
            
    if not state['stop_reason']:
         state['stop_reason'] = f"Simulation ended due to time limit (N_slots = {state['N_slots']})."

    # Return rtb_start_slot for plotting
    return np.array(traj), served_log, UAV_log, rtb_start_slot