import pytest
import torch

from pomegranate._utils import partition_sequences
from pomegranate.distributions import Exponential
from pomegranate.hmm import DenseHMM, SparseHMM


def make_model(hmm, distributions):
	edges = [[0.4, 0.4], [0.4, 0.4]]
	if hmm is SparseHMM:
		edges = [(a, b, 0.4) for a in distributions for b in distributions]
	return hmm(distributions, edges=edges, starts=[0.5, 0.5], ends=[0.2, 0.2],
		max_iter=1, init='first-k', random_state=0)


@pytest.mark.parametrize("hmm", [DenseHMM, SparseHMM])
@pytest.mark.parametrize("grouped", [False, True, "ragged"])
@pytest.mark.parametrize("initialize_only", [True, False])
def test_weighted_initialization(hmm, grouped, initialize_only):
	first = torch.tensor([[1.], [11.], [3.], [13.]])
	second = torch.tensor([[2.], [12.], [4.], [14.]])
	if grouped == "ragged":
		second = second[:3]
		X, weights = [first, second], [1., 3.]
	elif grouped:
		X, weights = [first.unsqueeze(0), second.unsqueeze(0)], [[1.], [3.]]
	else:
		X, weights = torch.stack([first, second]), [1., 3.]

	expected = []
	for lower, upper in [(0, 10), (10, 20)]:
		a = first[(first >= lower) & (first < upper)]
		b = second[(second >= lower) & (second < upper)]
		expected.append((a.sum() + 3 * b.sum()) / (len(a) + 3 * len(b)))

	model = make_model(hmm, [Exponential(), Exponential()])
	if initialize_only:
		X, weights, _ = partition_sequences(X, sample_weight=weights)
		model._initialize(X, sample_weight=weights)
		for distribution, scale in zip(model.distributions, expected):
			torch.testing.assert_close(distribution.scales, scale.reshape(1))
	else:
		reference = make_model(hmm, [Exponential([v]) for v in expected])
		reference.fit(X, sample_weight=weights)
		model.fit(X, sample_weight=weights)
		for actual, exp in zip(model.distributions, reference.distributions):
			torch.testing.assert_close(actual.scales, exp.scales)
		torch.testing.assert_close(model.starts, reference.starts)
		torch.testing.assert_close(model.ends, reference.ends)


@pytest.mark.parametrize("hmm", [DenseHMM, SparseHMM])
@pytest.mark.parametrize("weights", [[1.], [1., 2., 3.], [1., -1.]])
def test_invalid_initialization_weights(hmm, weights):
	X = torch.tensor([[[1.], [11.]], [[2.], [12.]]])
	model = make_model(hmm, [Exponential(), Exponential()])
	with pytest.raises(ValueError, match="sample_weight"):
		model.fit(X, sample_weight=weights)
