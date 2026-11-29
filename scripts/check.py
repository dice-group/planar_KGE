"""CPU checks for parameter ablations and the fixed nonplanar control."""
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MPLCONFIGDIR", "/tmp/planar-mpl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import networkx as nx
import torch
from exp_runner.trainer import ModelRoster, Trainer
from evaluation.evaluator import Evaluator
from evaluation.mechanism_probes import SelfCandidateRanks
from evaluation.selfcand_realkg import self_candidate_rate
from evaluation.qc_concentration import dataset_path


def check():
    triples = [line.split() for line in (ROOT / "KGs/nonplanar/full_graph.txt").read_text().splitlines()]
    graph = nx.Graph((h, t) for h, _, t in triples)
    assert (graph.number_of_nodes(), graph.number_of_edges()) == (1000, 2994)
    assert nx.is_connected(graph) and not nx.check_planarity(graph)[0]
    triple_set = {tuple(t) for t in triples}
    assert not any((t, r, h) in triple_set for h, r, t in triples)
    assert dataset_path("reuse", "apol", 2).parent.name == "apol_rk2"
    try:
        Trainer(ModelRoster(zero_entity_bias=True, tie_entity_bias=True))
    except ValueError:
        pass
    else:
        raise AssertionError("conflicting bias interventions accepted")

    with tempfile.TemporaryDirectory(prefix="planar_check_") as tmp:
        root = Path(tmp)
        graph_file = root / "full_graph.txt"
        graph_file.write_text("".join(f"e{i}\tr{i % 3}\te{(i + 1) % 24}\n" for i in range(24)))
        for model, flags in (
            ("TransH", {"freeze_transh_normal": True}),
            ("MuRE", {"freeze_relation_scaling": True}),
            ("MuRE", {"freeze_relation_scaling": True, "zero_entity_bias": True}),
            ("MuRE", {"freeze_relation_scaling": True, "tie_entity_bias": True}),
        ):
            run = root / (model + "_" + list(flags)[-1])
            trainer = Trainer(ModelRoster(models=(model,), dim=8, epochs=2,
                                          batch_size=8, neg_ratio=2, num_core=1,
                                          device="cpu", **flags))
            initial = {}
            build = trainer._build_model

            def capture(args):
                built = build(args)
                initial.update({k: v.detach().clone() for k, v in built.state_dict().items()})
                return built

            trainer._build_model = capture
            trainer.run(str(graph_file), str(run), model)
            state = torch.load(run / "model.pt", weights_only=True)
            assert torch.equal(state["relation_embeddings.weight"], initial["relation_embeddings.weight"])
            assert not torch.equal(state["entity_embeddings.weight"], initial["entity_embeddings.weight"])
            for name in ("b_h.weight", "b_t.weight"):
                if flags.get("zero_entity_bias"):
                    assert torch.count_nonzero(state[name]) == 0
                if flags.get("tie_entity_bias"):
                    assert torch.equal(state[name], state[name][0].expand_as(state[name]))
            config = json.loads((run / "configuration.json").read_text())
            assert all(config[key] == value for key, value in flags.items())
            scores = Evaluator(str(run)).score(str(graph_file), str(graph_file))
            assert 0 <= scores["H@1"] <= scores["MRR"] <= 1
            rate = self_candidate_rate(str(run), str(graph_file), str(graph_file), device="cpu")
            probe = SelfCandidateRanks.analyze(str(run), str(graph_file))
            assert abs(rate["S"] - probe["P(top wrong cand = self)"]) < 1e-7
            assert rate["bound_slack"] >= -1e-7
    print("Parameter, checkpoint, evaluation and nonplanar checks passed.")


if __name__ == "__main__":
    check()
