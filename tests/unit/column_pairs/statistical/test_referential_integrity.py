from unittest.mock import patch

import numpy as np
import pandas as pd

from sdmetrics.column_pairs.statistical import ReferentialIntegrity


class TestReferentialIntegrity:
    @patch('sdmetrics.column_pairs.statistical.referential_integrity.LOGGER')
    def test_compute_without_real_data(self, logger_mock):
        """Score synthetic foreign keys without checking real data or excluding nulls."""
        # Setup
        primary_keys = pd.Series([1, 2], name='id')
        foreign_keys = pd.Series([1, 2, 3, np.nan], name='parent_id')

        # Run
        score = ReferentialIntegrity.compute(
            real_data=None, synthetic_data=(primary_keys, foreign_keys)
        )

        # Assert
        assert score == 0.5
        logger_mock.info.assert_not_called()

    def test_compute_breakdown_without_real_data_composite_keys(self):
        """Match complete synthetic key pairs when no real data is available."""
        # Setup
        primary_keys = pd.DataFrame({'id': [1, 2], 'type': ['A', 'B']})
        foreign_keys = pd.DataFrame({'parent_id': [1, 1, 2], 'parent_type': ['A', 'B', 'B']})

        # Run
        result = ReferentialIntegrity.compute_breakdown(
            real_data=None, synthetic_data=(primary_keys, foreign_keys)
        )

        # Assert
        assert result == {'score': 2 / 3}

    def test_compute_breakdown_with_dataframes(self):
        """Test the ``compute_breakdown`` method with DataFrame inputs."""
        # Setup
        real_data = pd.DataFrame({'primary_key': [1, 2, 3, 4, 5], 'foreign_key': [1, 2, 3, 2, 1]})
        synthetic_data = pd.DataFrame({
            'primary_key': [1, 2, 3, 4, 5],
            'foreign_key': [1, 6, 3, 4, 5],
        })
        tuple_real = (real_data[['primary_key']], real_data[['foreign_key']])
        tuple_synthetic = (synthetic_data[['primary_key']], synthetic_data[['foreign_key']])

        metric = ReferentialIntegrity()

        # Run
        result = metric.compute_breakdown(tuple_real, tuple_synthetic)

        # Assert
        assert result == {'score': 0.8}

    def test_compute_breakdown_with_series(self):
        """Test the ``compute_breakdown`` method with Series inputs."""
        # Setup
        real_data = pd.DataFrame({'primary_key': [1, 2, 3, 4, 5], 'foreign_key': [1, 2, 3, 2, 1]})
        synthetic_data = pd.DataFrame({
            'primary_key': [1, 2, 3, 4, 5],
            'foreign_key': [1, 6, 3, 4, 5],
        })
        tuple_real = (real_data['primary_key'], real_data['foreign_key'])
        tuple_synthetic = (synthetic_data['primary_key'], synthetic_data['foreign_key'])

        # Run
        result = ReferentialIntegrity.compute_breakdown(tuple_real, tuple_synthetic)

        # Assert
        assert result == {'score': 0.8}

    @patch('sdmetrics.column_pairs.statistical.referential_integrity.LOGGER')
    def test_compute_breakdown_with_missing_relations_real_data(self, logger_mock):
        """Test the ``compute_breakdown`` when there is missing relationships in the real data."""
        # Setup
        real_data = pd.DataFrame({'primary_key': [1, 2, 3, 4, 5], 'foreign_key': [1, 2, 6, 2, 1]})
        synthetic_data = pd.DataFrame({
            'primary_key': [1, 2, 3, 4, 5],
            'foreign_key': [1, 6, 3, 4, 5],
        })

        tuple_real = (real_data[['primary_key']], real_data[['foreign_key']])
        tuple_synthetic = (synthetic_data[['primary_key']], synthetic_data[['foreign_key']])

        metric = ReferentialIntegrity()

        # Run
        result = metric.compute_breakdown(tuple_real, tuple_synthetic)

        # Assert
        expected_message = "The real data has foreign keys that don't reference any primary key."
        assert result == {'score': 0.8}
        logger_mock.info.assert_called_once_with(expected_message)

    @patch(
        'sdmetrics.column_pairs.statistical.referential_integrity.'
        'ReferentialIntegrity.compute_breakdown'
    )
    def test_compute(self, compute_breakdown_mock):
        """Test the ``compute`` method."""
        # Setup
        real_data = pd.DataFrame({'real': ['A', 'B', 'C', 'B', 'A']})
        synthetic_data = pd.DataFrame({'synth': ['A', 'B', 'C', 'D', 'E']})
        compute_breakdown_mock.return_value = {'score': 0.6}

        metric = ReferentialIntegrity()

        # Run
        result = metric.compute(real_data, synthetic_data)

        # Assert
        compute_breakdown_mock.assert_called_once_with(real_data, synthetic_data)
        assert result == 0.6

    def test_compute_with_nan_foreign_keys_real_data(self):
        """Test the ``compute`` method with NaN foreign keys inside the real data.

        Here, the score should be 1.0, whether or not the synthetic data have NaN values
        values, as the real data have null foreign keys.
        """
        # Setup
        parent_keys = pd.DataFrame({'pk': ['a', 'b', 'c']})
        real_fk = pd.DataFrame({'fk': ['a', 'a', 'b', 'c', np.nan]})
        synthetic_fk = pd.DataFrame({'fk': ['a', 'a', 'b', 'c', 'a']})
        synthetic_fk_with_nan = pd.DataFrame({'fk': ['a', 'a', 'b', 'c', np.nan]})

        metric = ReferentialIntegrity()

        # Run
        result = metric.compute(
            real_data=(parent_keys, real_fk), synthetic_data=(parent_keys, synthetic_fk)
        )
        result_with_nan = metric.compute(
            real_data=(parent_keys, real_fk), synthetic_data=(parent_keys, synthetic_fk_with_nan)
        )

        # Assert
        assert result == 1.0
        assert result_with_nan == 1.0

    def test_compute_with_nan_foreign_keys_only_synthetic_data(self):
        """Test the ``compute`` method with NaN foreign keys inside the synthetic data.

        Here, the real data have no null foreign keys, so the score should decrease as
        the number of NaN values in the synthetic data increases.
        """
        # Setup
        parent_keys = pd.DataFrame({'pk': ['a', 'b', 'c']})
        real_fk = pd.DataFrame({'fk': ['a', 'a', 'b', 'c', 'a']})
        synth_fk_0_nan = pd.DataFrame({'fk': ['a', 'a', 'b', 'c']})
        synth_fk_1_nan = pd.DataFrame({'fk': ['a', 'a', 'b', 'c', np.nan]})
        synth_fk_2_nan = pd.DataFrame({'fk': ['a', 'a', 'b', 'c', np.nan, np.nan]})

        metric = ReferentialIntegrity()

        # Run
        result_0 = metric.compute(
            real_data=(parent_keys, real_fk), synthetic_data=(parent_keys, synth_fk_0_nan)
        )
        result_1 = metric.compute(
            real_data=(parent_keys, real_fk), synthetic_data=(parent_keys, synth_fk_1_nan)
        )
        result_2 = metric.compute(
            real_data=(parent_keys, real_fk), synthetic_data=(parent_keys, synth_fk_2_nan)
        )

        # Assert
        assert result_0 == 1.0
        assert result_1 == 0.8
        assert result_2 == 2 / 3

    def test_compute_breakdown_composite_keys_two_columns(self):
        """Test ``compute_breakdown`` with composite keys."""
        # Setup
        real_data = pd.DataFrame({
            'id': [1, 2, 3, 4, 5],
            'type': ['A', 'A', 'B', 'B', 'C'],
            'fk_id': [1, 2, 3, 2, 1],
            'fk_type': ['A', 'A', 'B', 'X', 'A'],
        })

        synthetic_data = pd.DataFrame({
            'id': [1, 2, 3, 4, 5],
            'type': ['A', 'A', 'B', 'B', 'C'],
            'fk_id': [1, 2, 3, 4, 5],
            'fk_type': ['A', 'Z', 'B', 'B', 'C'],
        })

        metric = ReferentialIntegrity()

        tuple_real = (real_data[['id', 'type']], real_data[['fk_id', 'fk_type']])

        tuple_synthetic = (synthetic_data[['id', 'type']], synthetic_data[['fk_id', 'fk_type']])

        # Run
        result = metric.compute_breakdown(tuple_real, tuple_synthetic)

        # Assert
        assert result == {'score': 0.8}

    def test_compute_breakdown_composite_keys_multiple_columns(self):
        """Test ``compute_breakdown`` with multiple composite key columns."""
        # Setup
        real_data = pd.DataFrame({
            'id': [1, 2, 3, 4, 5],
            'type': ['A', 'A', 'B', 'B', 'C'],
            'region': ['US', 'EU', 'US', 'EU', 'APAC'],
            'fk_id': [1, 2, 3, 2, 1],
            '_merge': ['A', 'A', 'B', 'B', 'A'],
            'fk_region': ['US', 'EU', 'US', 'XX', 'US'],
        })
        synthetic_data = pd.DataFrame({
            'id': [1, 2, 3, 4, 5],
            'type': ['A', 'A', 'B', 'B', 'C'],
            'region': ['US', 'EU', 'US', 'EU', 'APAC'],
            'fk_id': [1, 2, 3, 4, 5],
            '_merge': ['A', 'A', 'B', 'B', 'C'],
            'fk_region': ['US', 'WRONG', 'US', 'EU', 'APAC'],
        })

        metric = ReferentialIntegrity()

        tuple_real = (
            real_data[['id', 'type', 'region']],
            real_data[['fk_id', '_merge', 'fk_region']],
        )

        tuple_synthetic = (
            synthetic_data[['id', 'type', 'region']],
            synthetic_data[['fk_id', '_merge', 'fk_region']],
        )

        # Run
        result = metric.compute_breakdown(tuple_real, tuple_synthetic)

        # Assert
        assert result == {'score': 0.8}

    def test_compute_breakdown_composite_keys_duplicate_primary_keys(self):
        """Test that duplicate PK rows do not inflate match counts."""
        # Setup
        real_data = pd.DataFrame({
            'id': [1, 1, 4, 5],
            'type': ['A', 'A', 'B', 'C'],
            'fk_id': [1, 2, 3, 4],
            'fk_type': ['A', 'B', 'B', 'C'],
        })

        synthetic_data = pd.DataFrame({
            'id': [1, 1, 2, 7],
            'type': ['A', 'A', 'B', 'D'],
            'fk_id': [1, 2, 3, 8],
            'fk_type': ['A', 'B', 'B', 'F'],
        })

        metric = ReferentialIntegrity()
        tuple_real = (real_data[['id', 'type']], real_data[['fk_id', 'fk_type']])
        tuple_synthetic = (synthetic_data[['id', 'type']], synthetic_data[['fk_id', 'fk_type']])

        # Run
        result = metric.compute_breakdown(tuple_real, tuple_synthetic)

        # Assert
        assert result == {'score': 0.50}

    def test_compute_breakdown_composite_keys_with_nan_values(self):
        """Test ``compute_breakdown`` with composite keys and random ``nan`` values."""
        # Setup
        real_data = pd.DataFrame({
            'id': [1, 2, 3, 4],
            'type': ['A', 'A', np.nan, np.nan],
            'fk_id': [1, 2, 3, 4],
            'fk_type': ['A', 'B', np.nan, np.nan],
        })

        synthetic_data = pd.DataFrame({
            'id': [1, 1, 2, 3],
            'type': ['A', 'A', np.nan, np.nan],
            'fk_id': [1, 2, 3, 3],
            'fk_type': ['A', 'B', np.nan, np.nan],
        })

        metric = ReferentialIntegrity()
        tuple_real = (real_data[['id', 'type']], real_data[['fk_id', 'fk_type']])
        tuple_synthetic = (synthetic_data[['id', 'type']], synthetic_data[['fk_id', 'fk_type']])

        # Run
        result = metric.compute_breakdown(tuple_real, tuple_synthetic)

        # Assert
        assert result == {'score': 0.75}

    def test_compute_breakdown_composite_keys_with_only_nan_values(self):
        """Test ``compute_breakdown`` with composite keys and only ``nan`` values."""
        # Setup
        real_data = pd.DataFrame({
            'id': [np.nan] * 4,
            'type': [np.nan] * 4,
            'fk_id': [np.nan] * 4,
            'fk_type': [np.nan] * 4,
        })

        synthetic_data = pd.DataFrame({
            'id': [np.nan] * 4,
            'type': [np.nan] * 4,
            'fk_id': [np.nan] * 4,
            'fk_type': [np.nan] * 4,
        })

        metric = ReferentialIntegrity()
        tuple_real = (real_data[['id', 'type']], real_data[['fk_id', 'fk_type']])
        tuple_synthetic = (synthetic_data[['id', 'type']], synthetic_data[['fk_id', 'fk_type']])

        # Run
        result = metric.compute_breakdown(tuple_real, tuple_synthetic)

        # Assert
        assert result == {'score': 1.0}

    def test_compute_breakdown_composite_keys_with_mixture_of_nans(self):
        """Test ``compute_breakdown`` with mixture of ``nan`` values."""
        # Setup
        real_data = pd.DataFrame({
            'id': ['A', 'B', 'C', 'D'],
            'type': [np.nan] * 4,
            'fk_id': ['A'] * 4,
            'fk_type': [np.nan] * 4,
        })

        synthetic_data = pd.DataFrame({
            'id': ['A', 'B', 'C', 'D'],
            'type': [np.nan] * 4,
            'fk_id': ['A', 'F'] * 2,
            'fk_type': [np.nan] * 4,
        })

        metric = ReferentialIntegrity()
        tuple_real = (real_data[['id', 'type']], real_data[['fk_id', 'fk_type']])
        tuple_synthetic = (synthetic_data[['id', 'type']], synthetic_data[['fk_id', 'fk_type']])

        # Run
        result = metric.compute_breakdown(tuple_real, tuple_synthetic)

        # Assert
        assert result == {'score': 0.5}

    def test__create_unique_name_single_column(self):
        """Test unique name generation with single PK and FK columns."""
        # Setup
        pk_columns = ['id']
        fk_columns = ['fk_id']

        # Run
        result = ReferentialIntegrity._create_unique_name(
            '__ri_indicator__', pk_columns + fk_columns
        )

        # Assert
        assert result == '__ri_indicator__'

    def test__create_unique_name_composite_columns(self):
        """Test unique name generation with composite PK and FK columns."""
        # Setup
        pk_columns = ['id', 'type']
        fk_columns = ['fk_id', 'fk_type']

        # Run
        result = ReferentialIntegrity._create_unique_name(
            '__ri_indicator__', pk_columns + fk_columns
        )

        # Assert
        assert result == '__ri_indicator__'

    def test__create_unique_name_exist_in_list(self):
        """Test behavior when both column lists are empty."""
        # Run
        result = ReferentialIntegrity._create_unique_name('__ri_indicator__', ['__ri_indicator__'])

        # Assert
        assert result == '__ri_indicator___'
