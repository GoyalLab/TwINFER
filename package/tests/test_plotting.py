"""Tests of the network figures."""
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from twinfer.plotting.network_plots import network_from_scenarios, plot_grn


class TestNetworkFromScenarios(unittest.TestCase):
    def setUp(self):
        # One pair per inference scenario.
        self.result = pd.DataFrame(dict(gene_x=["a", "a", "b", "c"], gene_y=["b", "c", "d", "d"], inference_scenario=[1, 2, 3, 4],
                                        z_rho_Delta=[0.1, 4.0, -3.0, 0.5]))

    def test_line_of_every_scenario(self):
        arguments, edges = network_from_scenarios(self.result)
        self.assertEqual(len(edges), 3)                       # scenario 1 has no edge
        styles = {frozenset(pair): style for pair, style in arguments["edge_styles"].items()}
        labels = arguments["node_labels"]
        style = lambda x, y: styles.get(frozenset((labels.index(x), labels.index(y))), "solid")
        self.assertIn(style("a", "c"), ("solid", "-"))
        for pair in (("b", "d"), ("c", "d")):
            self.assertNotIn(style(*pair), ("solid", "-"))

    def test_network_is_drawn(self):
        arguments, _ = network_from_scenarios(self.result)
        figure, axis = plot_grn(**arguments)
        self.assertEqual(len(axis.patches), 4)                # the nodes
        self.assertEqual([t.get_text() for t in axis.texts if t.get_text()], arguments["node_labels"])
        lines = [t.arrow_patch.get_linestyle() for t in axis.texts if getattr(t, "arrow_patch", None) is not None]
        self.assertTrue({"-", "--"} <= {dict(solid="-", dashed="--").get(line, line) for line in lines}, lines)
        plt.close(figure)
