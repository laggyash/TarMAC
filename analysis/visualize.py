"""
visualize.py

Visualization utilities for TarMAC communication.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


class CommunicationVisualizer:

    def __init__(self, episode):

        self.episode = episode

    ####################################################################
    # Heatmap
    ####################################################################

    def plot_attention_heatmap(
        self,
        timestep,
        round_id=0,
        save_path=None,
        show=True
    ):

        attention = (
            self.episode
            .get_attention(timestep, round_id)
            .numpy()
        )

        n_agents = attention.shape[0]

        plt.figure(figsize=(7, 6))

        plt.imshow(attention, cmap="viridis")

        plt.colorbar(label="Attention Weight")

        plt.xticks(range(n_agents))
        plt.yticks(range(n_agents))

        plt.xlabel("Sender")
        plt.ylabel("Receiver")

        plt.title(
            f"Attention Matrix\n"
            f"Timestep {timestep}"
        )

        if save_path is not None:

            Path(save_path).parent.mkdir(
                parents=True,
                exist_ok=True
            )

            plt.savefig(
                save_path,
                dpi=200,
                bbox_inches="tight"
            )

        if show:
            plt.show()

        plt.close()

    ####################################################################
    # Communication Graph
    ####################################################################

    def plot_communication_graph(
        self,
        timestep,
        round_id=0,
        threshold=0.20,
        save_path=None,
        show=True
    ):

        attention = (
            self.episode
            .get_attention(timestep, round_id)
            .numpy()
        )

        n_agents = attention.shape[0]

        G = nx.DiGraph()

        for agent in range(n_agents):

            G.add_node(agent)

        for receiver in range(n_agents):

            for sender in range(n_agents):

                weight = attention[receiver, sender]

                if weight >= threshold:

                    G.add_edge(
                        sender,
                        receiver,
                        weight=weight
                    )

        pos = nx.circular_layout(G)

        plt.figure(figsize=(7, 7))

        nx.draw_networkx_nodes(
            G,
            pos,
            node_size=900
        )

        nx.draw_networkx_labels(
            G,
            pos
        )

        widths = [
            5 * G[u][v]["weight"]
            for u, v in G.edges()
        ]

        nx.draw_networkx_edges(
            G,
            pos,
            width=widths,
            arrows=True,
            arrowsize=20
        )

        plt.title(
            f"Communication Graph\n"
            f"Timestep {timestep}"
        )

        plt.axis("off")

        if save_path is not None:

            Path(save_path).parent.mkdir(
                parents=True,
                exist_ok=True
            )

            plt.savefig(
                save_path,
                dpi=200,
                bbox_inches="tight"
            )

        if show:
            plt.show()

        plt.close()

    ####################################################################
    # Text Summary
    ####################################################################

    def show_timestep(
        self,
        timestep,
        round_id=0
    ):

        attention = (
            self.episode
            .get_attention(timestep, round_id)
            .numpy()
        )

        print()

        print("=" * 60)

        print(f"Timestep {timestep}")

        print("=" * 60)

        for receiver in range(attention.shape[0]):

            sender = np.argmax(attention[receiver])

            weight = attention[
                receiver,
                sender
            ]

            print(
                f"Receiver {receiver}"
                f" listens most to "
                f"Sender {sender}"
                f" ({weight:.3f})"
            )