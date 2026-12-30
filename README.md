# UAV-Aided SWIPT for IoT Networks

A Python simulation of a battery-limited UAV that flies over a field of IoT sensor nodes and serves them using **SWIPT** (Simultaneous Wireless Information and Power Transfer). While hovering near a node, the UAV transmits one signal that the node splits: part is harvested as energy and part is decoded as data.

## What it does
- Places 15 sensor nodes at random in an 800 m x 800 m area. Each node has a deadline and a minimum power requirement.
- Models the wireless link: path loss, energy harvested at the node, and the data rate from the Shannon formula.
- A greedy scheduler picks the next node to visit, based on its deadline (urgency), the distance and the energy cost.
- The UAV returns to its home base before the battery runs too low.
- A node counts as served when the UAV comes within 30 m and the energy and rate requirements are met.
- Saves graphs of the node layout and the UAV trajectory, and prints a results summary.

## Project structure
```text
main.py        # builds the scenario, runs the simulation, plots, prints metrics
uav_swipt.py   # link model, scheduler, UAV movement and simulation loop
run.py         # runs main.py and opens the output graphs
config.json    # all simulation parameters
outputs/       # generated graphs and summary
```

## Key parameters (config.json)
| Parameter | Value |
|---|---|
| Sensor nodes | 15 |
| Area | 800 m x 800 m |
| UAV altitude | 50 m |
| Max speed | 25 m/s |
| Transmit power | 1 W |
| Energy harvesting efficiency | 0.6 |
| Power / information split (rho) | 0.5 |
| Minimum data rate | 10 kbps |

## Run
```bash
pip install numpy pandas matplotlib scikit-learn
python run.py
```
Graphs and results appear in the `outputs` folder.

## Output examples
- `outputs/node_locations.png`: initial node layout and UAV home base
- `outputs/trajectory.png`: UAV path, coloured by time, with served and unserved nodes

## Limitations
- This is a simplified simulation with a simple channel model and a greedy scheduler, not an optimal one.
- The reported accuracy, precision and recall compare which nodes were served with which nodes were feasible, so they mainly reflect the fraction of nodes served.
- Results depend on the random node layout. With the default seed (42) all 15 nodes are served; across 20 other random layouts an average of about 12 of 15 nodes were served (range 10 to 15).