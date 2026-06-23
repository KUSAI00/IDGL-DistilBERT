import os
import sys
import yaml
import torch
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import argparse
import random  # Added for seeding

# Add current directory to sys.path to ensure imports work
sys.path.append(os.getcwd())

from core.model_handler import ModelHandler
from core.utils.data_utils import vectorize_input
from core.layers.anchor import batch_sample_anchors, compute_anchor_adj, batch_select_from_tensor
from core.utils.generic_utils import to_cuda

def get_config(config_path):
    with open(config_path, "r") as setting:
        config = yaml.load(setting, Loader=yaml.FullLoader)
    return config

def set_seed(seed=42):
    """Sets the seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def visualize_heatmap(adj, row_tokens, col_tokens, save_path, title="Attention Heatmap", target=None):
    """
    Visualizes the adjacency matrix as a heatmap.
    
    Args:
        adj: Adjacency matrix (numpy array). [num_rows, num_cols]
        row_tokens: List of tokens for y-axis.
        col_tokens: List of tokens for x-axis.
        save_path: Path to save the image.
    """
    plt.figure(figsize=(10, 8))
    
    # Plot heatmap
    plt.imshow(adj, cmap='Blues', aspect='auto', interpolation='nearest')
    plt.colorbar()
    
    # Set ticks
    plt.xticks(np.arange(len(col_tokens)), col_tokens, rotation=90, fontsize=8)
    plt.yticks(np.arange(len(row_tokens)), row_tokens, fontsize=8)
    
    full_title = title
    if target is not None:
        full_title += f" (Target: {target:.4f})"
    
    plt.title(full_title)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved heatmap to {save_path}")

def visualize_induced_graph(adj, tokens, anchor_indices=None, save_path="graph.png", title="Induced Graph", target=None):
    """
    Visualizes the induced graph.
    """
    plt.figure(figsize=(14, 12))
    G = nx.DiGraph() # Use directed graph to show flow
    
    num_nodes = len(tokens)
    
    # Add nodes
    node_colors = []
    node_sizes = []
    
    # Determine anchor set for quick lookup
    anchor_set = set(anchor_indices) if anchor_indices is not None else set()
    
    for i in range(num_nodes):
        G.add_node(i, label=tokens[i])
        if i in anchor_set:
            node_colors.append('red') # Anchors are red
            node_sizes.append(600)
        else:
            node_colors.append('skyblue') # Others are blue
            node_sizes.append(300)
            
    # Add edges
    # Check if adj is Node-Anchor or Node-Node
    if anchor_indices is not None:
        # Node-Anchor adjacency: [num_nodes, num_anchors]
        # Edge from Node i to Anchor j (which is node anchor_indices[j])
        num_anchors = len(anchor_indices)
        for i in range(num_nodes):
            for j in range(num_anchors):
                weight = adj[i, j]
                if weight > 0.01: # Threshold to avoid clutter
                    target_node = anchor_indices[j]
                    if i != target_node: # Remove self loops
                        G.add_edge(i, target_node, weight=weight)
    else:
        # Node-Node adjacency: [num_nodes, num_nodes]
        for i in range(num_nodes):
            for j in range(num_nodes):
                if i == j: continue
                weight = adj[i, j]
                if weight > 0.01:
                    G.add_edge(i, j, weight=weight)
    
    pos = nx.spring_layout(G, seed=42) # Consistent layout
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.8)
    
    # Draw edges
    edges = G.edges()
    if edges:
        weights = [G[u][v]['weight'] * 2 for u, v in edges] # Scale width
        nx.draw_networkx_edges(G, pos, width=weights, alpha=0.5, arrowstyle='->', arrowsize=10)
    
    # Draw labels
    nx.draw_networkx_labels(G, pos, labels={i: tokens[i] for i in range(num_nodes)}, font_size=7)
    
    full_title = title
    if target is not None:
        full_title += f" (Target: {target:.4f})"
    
    plt.title(full_title)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Saved visualization to {save_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-config', '--config', required=True, type=str, help='path to the config file')
    args = parser.parse_args()
    
    # 1. Set Constant Seed
    set_seed(42)
    
    config = get_config(args.config)
    
    # Hack to allow loading from existing directory without ModelHandler complaining
    if config['out_dir'] and os.path.exists(config['out_dir']):
        params_path = os.path.join(config['out_dir'], 'params.saved')
        if os.path.exists(params_path):
            print(f"Output directory {config['out_dir']} exists and contains params.saved, treating as pretrained model directory.")
            config['pretrained'] = config['out_dir']
            config['out_dir'] = None
        else:
            print(f"Output directory {config['out_dir']} exists but NO params.saved found.")
            print("Redirecting output to a temporary directory to avoid Logger error and initializing random model.")
            config['out_dir'] = config['out_dir'] + '_viz_tmp'
            
    # Initialize ModelHandler
    print(f"Loading model with config: {args.config}")
    model_handler = ModelHandler(config)
    
    # Attempt to load saved model
    try:
        model_handler.model.init_saved_network(model_handler.dirname)
        model_handler.model.network = model_handler.model.network.to(model_handler.device)
        print(f"Loaded model from {model_handler.dirname}")
        model_handler.model.network.eval()
    except Exception as e:
        print(f"Could not load model from {model_handler.dirname}: {e}")
        print("Using initialized model (random weights) for visualization demonstration.")
    
    # Get test data
    if model_handler.test_loader is None:
        print("No test set found in config.")
        return
        
    print("Getting test batch...")
    test_loader = model_handler.test_loader
    # Get one batch
    input_batch = test_loader.get_batch(0) # Get first batch
    if input_batch is None:
        print("Test loader is empty.")
        return
        
    x_batch = vectorize_input(input_batch, config, training=False, device=model_handler.device)
    
    network = model_handler.model.network
    
    # Run graph learning logic
    context, context_lens = x_batch['context'], x_batch['context_lens']
    targets = x_batch['targets']
    
    # Prepare init graph
    raw_context_vec, context_vec, context_mask, init_adj = network.prepare_init_graph(context, context_lens)
    
    init_node_vec = context_vec
    if config.get('use_distilbert', False):
        raw_node_vec = network.word_embed.get_contextual_embeddings(input_ids=context, attention_mask=context_mask)
    else:
        raw_node_vec = raw_context_vec
    node_mask = context_mask
    
    scalable_run = config.get('scalable_run', False)
    
    if scalable_run:
        print("Running in Scalable (Anchor) mode")
        # Randomly sample s anchor nodes (seeded now)
        init_anchor_vec, anchor_mask, sampled_node_idx, max_num_anchors = batch_sample_anchors(
            init_node_vec, network.config.get('ratio_anchors', 0.2), node_mask=node_mask, device=model_handler.device
        )
        raw_anchor_vec = batch_select_from_tensor(raw_node_vec, sampled_node_idx, max_num_anchors, model_handler.device)
        
        # Compute n x s node-anchor relationship matrix
        cur_node_anchor_adj = network.learn_graph(
            network.graph_learner, raw_node_vec, anchor_features=raw_anchor_vec, node_mask=node_mask, anchor_mask=anchor_mask
        )
        
        adj_batch = cur_node_anchor_adj.detach().cpu().numpy()
        
    else:
        print("Running in Standard (Node-Node) mode")
        cur_raw_adj, cur_adj = network.learn_graph(
            network.graph_learner, raw_node_vec, network.graph_skip_conn, node_mask=node_mask, 
            graph_include_self=network.graph_include_self, init_adj=init_adj
        )
        adj_batch = cur_adj.detach().cpu().numpy()
        sampled_node_idx = None

    # Visualization
    output_dir = "visualizations_mrd"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    if config.get('use_distilbert', False):
        from core.utils.bert_utils import DistilBertTokenizerWrapper
        tokenizer_wrapper = DistilBertTokenizerWrapper()
        tokenizer = tokenizer_wrapper.tokenizer
    else:
        vocab = model_handler.model.vocab_model.word_vocab
    
    num_to_visualize = min(5, x_batch['batch_size'])
    
    for b in range(num_to_visualize):
        # Get tokens
        token_ids = context[b].cpu().numpy()
        length = context_lens[b].item()
        token_ids = token_ids[:length]
        
        if config.get('use_distilbert', False):
            tokens = tokenizer.convert_ids_to_tokens(token_ids)
        else:
            tokens = [vocab.getWord(tid) for tid in token_ids]
        
        target_val = targets[b].item()
        
        # Determine Adjacency and Visuals
        if scalable_run:
            anchors_indices = sampled_node_idx[b].cpu().numpy()
            num_anchors = len(anchors_indices)
            
            # Extract relevant submatrix: [length, num_anchors]
            adj = adj_batch[b][:length, :num_anchors]
            
            # Get anchor tokens for heatmap labels
            anchor_tokens = [tokens[idx] for idx in anchors_indices]
            
            # 1. Node-Link Graph
            visualize_induced_graph(adj, tokens, anchor_indices=anchors_indices, 
                                    save_path=os.path.join(output_dir, f"sample_{b}_graph.png"),
                                    title=f"Sample {b}", target=target_val)
                                    
            # 2. Heatmap
            visualize_heatmap(adj, tokens, anchor_tokens,
                              save_path=os.path.join(output_dir, f"sample_{b}_heatmap.png"),
                              title=f"Sample {b} Node-Anchor Attention", target=target_val)
                              
        else:
            # Standard Mode
            adj = adj_batch[b][:length, :length]
            
            # 1. Node-Link Graph
            visualize_induced_graph(adj, tokens, anchor_indices=None,
                                    save_path=os.path.join(output_dir, f"sample_{b}_graph.png"),
                                    title=f"Sample {b}", target=target_val)
                                    
            # 2. Heatmap
            visualize_heatmap(adj, tokens, tokens,
                              save_path=os.path.join(output_dir, f"sample_{b}_heatmap.png"),
                              title=f"Sample {b} Node-Node Attention", target=target_val)

if __name__ == "__main__":
    main()