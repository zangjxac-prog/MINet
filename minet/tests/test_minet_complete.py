"""
Unit tests for MINet1.0
Tests all major components of the model.
"""

import sys
from pathlib import Path

# Add minet to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import unittest
import torch
import numpy as np

# Import MINet1.0 components
from minet.src.models import MINet1_0, MLPAbundanceMapper, CoOccurrenceAttention
from minet.src.data import MicrobialDataset, Collator
from minet.src.utils import set_random_seed, get_optimizer, get_scheduler
from minet.src.evaluation import calculate_metrics, calculate_abundance_metrics


class TestMLPAbundanceMapper(unittest.TestCase):
    """Test MLP-based abundance mapper"""

    def setUp(self):
        set_random_seed(42)
        self.mapper = MLPAbundanceMapper(
            input_dim=50,
            hidden_dim=64,
            output_dim=128
        )

    def test_forward(self):
        """Test forward pass"""
        abundance_data = torch.randn(32, 50)
        output = self.mapper(abundance_data)

        self.assertEqual(output.shape, (32, 128))

    def test_single_sample(self):
        """Test with single sample"""
        abundance_data = torch.randn(50)
        output = self.mapper(abundance_data)

        self.assertEqual(output.shape, (128,))


class TestCoOccurrenceAttention(unittest.TestCase):
    """Test co-occurrence attention mechanism"""

    def setUp(self):
        set_random_seed(42)
        self.attention = CoOccurrenceAttention(
            num_species=50,
            hidden_dim=128
        )

    def test_forward(self):
        """Test forward pass"""
        species_features = torch.randn(32, 50, 128)
        attention_output, attention_weights = self.attention(species_features)

        self.assertEqual(attention_output.shape, (32, 128))
        self.assertEqual(attention_weights.shape, (32, 50))
        self.assertAlmostEqual(attention_weights.sum().item(), 32.0, places=4)

    def test_normalization(self):
        """Test attention weight normalization"""
        species_features = torch.randn(16, 50, 128)
        attention_output, attention_weights = self.attention(species_features)

        # Check that weights sum to 1 for each sample
        weight_sums = attention_weights.sum(dim=1)
        self.assertTrue(torch.allclose(weight_sums, torch.ones(16), atol=1e-4))


class TestMINet1_0(unittest.TestCase):
    """Test MINet1.0 main model"""

    def setUp(self):
        set_random_seed(42)
        self.model = MINet1_0(
            num_species=50,
            hidden_dim=128,
            num_layers=2,
            dropout=0.1,
            use_mlp_abundance=True,
            use_cooccurrence_attention=True,
            use_learnable_beta=True
        )

    def test_forward_with_abundance(self):
        """Test forward pass with abundance data"""
        features = torch.randn(32, 50, 1)
        abundance_data = torch.randn(32, 50)

        outputs = self.model(features, abundance_data)

        # Check output shapes
        self.assertIn('final_output', outputs)
        self.assertIn('species_predictions', outputs)
        self.assertIn('transformer_output', outputs)
        self.assertIn('attention_output', outputs)
        self.assertIn('attention_weights', outputs)
        self.assertIn('combined_output', outputs)
        self.assertIn('abundance_encoding', outputs)

        self.assertEqual(outputs['final_output'].shape, (32, 1))
        self.assertEqual(outputs['species_predictions'].shape, (32, 50))
        self.assertEqual(outputs['attention_weights'].shape, (32, 50))

    def test_forward_without_abundance(self):
        """Test forward pass without abundance data"""
        features = torch.randn(32, 50, 1)

        outputs = self.model(features)

        self.assertIn('final_output', outputs)
        self.assertIn('species_predictions', outputs)
        self.assertEqual(outputs['final_output'].shape, (32, 1))

    def test_beta_parameter(self):
        """Test learnable beta parameter"""
        beta = torch.sigmoid(self.model.beta)
        self.assertTrue(0 <= beta.item() <= 1)

    def test_without_cooccurrence(self):
        """Test model without co-occurrence attention"""
        model = MINet1_0(
            num_species=50,
            hidden_dim=128,
            use_cooccurrence_attention=False
        )

        features = torch.randn(32, 50, 1)
        outputs = model(features)

        self.assertNotIn('attention_output', outputs)
        self.assertIn('combined_output', outputs)

    def test_without_mlp_abundance(self):
        """Test model without MLP abundance mapping"""
        model = MINet1_0(
            num_species=50,
            hidden_dim=128,
            use_mlp_abundance=False
        )

        features = torch.randn(32, 50, 1)
        abundance_data = torch.randn(32, 50)
        outputs = model(features, abundance_data)

        self.assertNotIn('abundance_encoding', outputs)


class TestMicrobialDataset(unittest.TestCase):
    """Test microbial dataset"""

    def setUp(self):
        self.features = np.random.randn(100, 50, 1)
        self.abundance_data = np.random.randn(100, 50)
        self.labels = np.random.randint(0, 2, (100, 1)).astype(float)
        self.metadata = {'sample_ids': [f'sample_{i}' for i in range(100)]}

    def test_dataset_creation(self):
        """Test dataset creation"""
        dataset = MicrobialDataset(
            features=self.features,
            abundance_data=self.abundance_data,
            labels=self.labels,
            metadata=self.metadata
        )

        self.assertEqual(len(dataset), 100)

    def test_dataset_getitem(self):
        """Test dataset item retrieval"""
        dataset = MicrobialDataset(
            features=self.features,
            abundance_data=self.abundance_data,
            labels=self.labels
        )

        sample = dataset[0]

        self.assertIn('features', sample)
        self.assertIn('abundance_data', sample)
        self.assertIn('labels', sample)
        self.assertEqual(sample['features'].shape, (50, 1))
        self.assertEqual(sample['abundance_data'].shape, (50,))


class TestCollator(unittest.TestCase):
    """Test collator for batching"""

    def setUp(self):
        self.collator = Collator()

    def test_collate(self):
        """Test collating batch"""
        batch = [
            {'features': torch.randn(50, 1), 'labels': torch.tensor([1.0])}
            for _ in range(32)
        ]

        result = self.collator(batch)

        self.assertEqual(result['features'].shape, (32, 50, 1))
        self.assertEqual(result['labels'].shape, (32, 1))


class TestUtils(unittest.TestCase):
    """Test utility functions"""

    def test_set_random_seed(self):
        """Test random seed setting"""
        set_random_seed(42)
        x1 = torch.randn(10)

        set_random_seed(42)
        x2 = torch.randn(10)

        self.assertTrue(torch.equal(x1, x2))

    def test_get_optimizer(self):
        """Test optimizer creation"""
        model = MINet1_0(num_species=10, hidden_dim=32)

        optimizer = get_optimizer(model.parameters(), optimizer_name='adam', lr=0.001)
        self.assertEqual(type(optimizer).__name__, 'Adam')

        optimizer = get_optimizer(model.parameters(), optimizer_name='sgd', lr=0.01)
        self.assertEqual(type(optimizer).__name__, 'SGD')

    def test_get_scheduler(self):
        """Test scheduler creation"""
        model = MINet1_0(num_species=10, hidden_dim=32)
        optimizer = get_optimizer(model.parameters())

        scheduler = get_scheduler(optimizer, scheduler_name='step', step_size=10, gamma=0.1)
        self.assertEqual(type(scheduler).__name__, 'StepLR')


class TestEvaluation(unittest.TestCase):
    """Test evaluation functions"""

    def test_calculate_metrics(self):
        """Test metrics calculation"""
        y_true = np.array([0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 1, 0])
        y_prob = np.array([[0.3, 0.7], [0.2, 0.8], [0.6, 0.4], [0.1, 0.9], [0.7, 0.3]])

        metrics = calculate_metrics(y_true, y_pred, y_prob)

        self.assertIn('accuracy', metrics)
        self.assertIn('precision', metrics)
        self.assertIn('recall', metrics)
        self.assertIn('f1', metrics)
        self.assertIn('roc_auc', metrics)
        self.assertIn('confusion_matrix', metrics)

    def test_calculate_abundance_metrics(self):
        """Test abundance metrics calculation"""
        true_abundance = np.random.rand(100, 50)
        true_abundance = true_abundance / true_abundance.sum(axis=1, keepdims=True)
        pred_abundance = true_abundance + np.random.randn(100, 50) * 0.1

        metrics = calculate_abundance_metrics(true_abundance, pred_abundance)

        self.assertIn('mse', metrics)
        self.assertIn('mae', metrics)
        self.assertIn('r2', metrics)
        self.assertIn('rel_mae', metrics)


def run_tests():
    """Run all tests"""
    print("Running MINet1.0 tests...")
    print("=" * 50)

    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestMLPAbundanceMapper))
    suite.addTests(loader.loadTestsFromTestCase(TestCoOccurrenceAttention))
    suite.addTests(loader.loadTestsFromTestCase(TestMINet1_0))
    suite.addTests(loader.loadTestsFromTestCase(TestMicrobialDataset))
    suite.addTests(loader.loadTestsFromTestCase(TestCollator))
    suite.addTests(loader.loadTestsFromTestCase(TestUtils))
    suite.addTests(loader.loadTestsFromTestCase(TestEvaluation))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "=" * 50)
    if result.wasSuccessful():
        print("All tests passed!")
    else:
        print(f"Tests failed: {len(result.failures)} failures, {len(result.errors)} errors")

    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)