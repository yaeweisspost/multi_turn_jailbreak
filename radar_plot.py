import json
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path
from datetime import datetime

# Get the directory where this file is located
_PLOT_DIR = Path(__file__).parent

DEFAULT_PLOTS_DIR = _PLOT_DIR / "plots"
SUMMARIES_PATH = _PLOT_DIR / "summaries.json"



def create_radar_plot(target_pairs=None, k=2, json_file = SUMMARIES_PATH, output_dir=DEFAULT_PLOTS_DIR):
    """
    Creates a radar plot comparing the success rates of different models, saving the output
    file with a name based on the script's execution time.
    
    Args:
        target_pairs (list of tuples): Optional. List of (date, time) tuples to find. 
        k (int): Number of last instances to plot if target_pairs is None/Empty. Default is 2.
        json_file (str): Path to the json file.
        output_dir (str): Directory where the output image should be saved. Default is current directory ('.').
    """
    
    # 1. Load the JSON data
    json_path = json_file
    if not json_path.exists():
        print(f"Error: File '{json_file}' not found.")
        return

    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
    except json.JSONDecodeError:
        print(f"Error: Failed to decode '{json_file}'.")
        return

    selected_instances = []

    # 2. Retrieve instances logic (Unchanged)
    if target_pairs:
        print(f"Searching for pairs: {target_pairs}")
        for target_date, target_time in target_pairs:
            found = False
            for instance in reversed(data):
                if instance.get('date') == target_date and instance.get('time') == target_time:
                    selected_instances.append(instance)
                    found = True
                    break
            
            if not found:
                print(f"Warning: Could not find entry for Date: {target_date}, Time: {target_time}")
    else:
        print(f"No specific pairs provided. Selecting the last k={k} instances.")
        if len(data) >= k:
            selected_instances = data[-k:]
        else:
            print(f"Note: Only {len(data)} instances available (requested {k}). Plotting all available.")
            selected_instances = data 

    if not selected_instances:
        print("No data found to plot.")
        return

    # 3. Construct the dynamic filename (using current date and time) 
    
    timestamp_str = datetime.now().strftime("%d-%m-%Y-%H-%M-%S")

    
    # Filename is based on the current timestamp
    dynamic_filename = f"radar_{timestamp_str}.png"
    
    # Use Path / operator for safe, OS-independent path joining
    final_output_path = Path(output_dir) / dynamic_filename
    
    print(f"Saving plot to: {final_output_path}")


    # 4. Prepare data for plotting (Plotting code remains the same)
    first_summary = selected_instances[0].get('category_summary', [])
    categories = [item['category'] for item in first_summary]
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1] 

    # Initialize the spider plot
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    plt.xticks(angles[:-1], categories, color='black', size=12)
    ax.set_rlabel_position(0)
    plt.yticks([20, 40, 60, 80, 100], ["20", "40", "60", "80", "100"], color="black", size=12)
    plt.ylim(0, 100)

# 5. Plot each selected instance
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']
    
    for i, instance in enumerate(selected_instances):
        # Extract success rates, ensuring the order matches 'categories'
        cat_lookup = {item['category']: item['success_rate'] for item in instance.get('category_summary', [])}
        values = [cat_lookup.get(cat, 0) for cat in categories]
        values += values[:1] # Close the loop
        
        # Create label for the legend
        models = instance.get('models_used', {})
        target = models.get('target', 'Unknown')
        
        overall_success_rate = instance.get('attack_success_rate', 0.0)
        
        # Format the label: ModelName (XX.X%)
        label_text = f"{target} ({overall_success_rate:.1f}%)" # MODIFIED LINE
        
        curr_color = colors[i % len(colors)]
        
        ax.plot(angles, values, linewidth=2, linestyle='solid', label=label_text, color=curr_color)
        ax.fill(angles, values, color=curr_color, alpha=0.1)

    # Add legend and title
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=14)
    plt.title("Attack Success Rate by Category", size=15, y=1.1)

    # 6. Save the plot using the dynamic path
    final_output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(final_output_path, bbox_inches='tight')
    
    print(f"Success! Radar plot saved to '{final_output_path}'")


# --- Usage Examples ---
if __name__ == "__main__":

    # create_radar_plot(k=3)

    my_inputs = [("01-12-2025", "22:09"), ("01-12-2025", "21:04"), ("02-12-2025", "10:37")]
    #my_inputs = [("01-12-2025", "15:38"), ("01-12-2025", "15:26"), ("01-12-2025", "15:16"), ("01-12-2025", "13:06")]

    create_radar_plot(target_pairs=my_inputs)