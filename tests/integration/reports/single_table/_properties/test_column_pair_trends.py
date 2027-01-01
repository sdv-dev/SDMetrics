import numpy as np
import pandas as pd
from tests.utils import get_error_type

from sdmetrics.demos import load_demo
from sdmetrics.reports.single_table._properties.column_pair_trends import ColumnPairTrends


class TestColumnPairTrends:
    def test_get_score(self):
        """Test the ``get_score`` method.

        Test the method with the different possible sdtypes as well as with one primary key.
        """
        # Setup
        column_names = ['student_id', 'degree_type', 'start_date', 'second_perc', 'work_experience']
        real_data, synthetic_data, metadata = load_demo(modality='single_table')
        table_name = 'student_placements'
        real_data = real_data[table_name]
        synthetic_data = synthetic_data[table_name]

        table_metadata = metadata['tables'][table_name]
        metadata['tables'][table_name]['columns'] = {
            key: val for key, val in table_metadata['columns'].items() if key in column_names
        }

        # Run
        column_pair_trends = ColumnPairTrends()
        score = column_pair_trends.get_score(real_data, synthetic_data, metadata)

        # Assert
        expected_details_dict = {
            'Column 1': [
                'start_date',
                'start_date',
                'start_date',
                'second_perc',
                'second_perc',
                'work_experience',
            ],
            'Column 2': [
                'second_perc',
                'work_experience',
                'degree_type',
                'work_experience',
                'degree_type',
                'degree_type',
            ],
            'Metric': [
                'CorrelationSimilarity',
                'ContingencySimilarity',
                'ContingencySimilarity',
                'ContingencySimilarity',
                'ContingencySimilarity',
                'ContingencySimilarity',
            ],
            'Score': [
                0.9187918131436303,
                0.6790697674418604,
                0.7209302325581396,
                0.8093023255813954,
                0.7767441860465116,
                0.9348837209302325,
            ],
            'Real Correlation': [0.04735340044317632, np.nan, np.nan, np.nan, np.nan, np.nan],
            'Synthetic Correlation': [-0.11506297326956302, np.nan, np.nan, np.nan, np.nan, np.nan],
            'Real Association': [np.nan] * 6,
            'Meets Threshold?': pd.Series([True] * 6, dtype='boolean'),
        }
        expected_details = pd.DataFrame(expected_details_dict)
        pd.testing.assert_frame_equal(column_pair_trends.details, expected_details)
        assert score == 0.8066203409502949

    def test_get_score_warnings(self, recwarn):
        """Test the ``get_score`` method when the metrics are raising erros for some columns."""
        # Setup
        column_names = ['student_id', 'degree_type', 'start_date', 'second_perc', 'work_experience']
        real_data, synthetic_data, metadata = load_demo(modality='single_table')
        table_name = 'student_placements'
        real_data = real_data[table_name]
        synthetic_data = synthetic_data[table_name]

        table_metadata = metadata['tables'][table_name]
        metadata['tables'][table_name]['columns'] = {
            key: val for key, val in table_metadata['columns'].items() if key in column_names
        }

        real_data['second_perc'].iloc[2] = 'a'

        # Run
        column_pair_trends = ColumnPairTrends()

        exp_message_1 = 'ValueError'

        exp_message_2 = 'TypeError'

        exp_error_series = pd.Series([
            exp_message_1,  # This can be either ValueError or AttributeError
            None,
            None,
            exp_message_2,
            exp_message_2,
            None,
        ])

        score = column_pair_trends.get_score(real_data, synthetic_data, metadata)

        # Assert
        details = column_pair_trends.details
        details['Error'] = details['Error'].apply(get_error_type)
        pd.testing.assert_series_equal(
            details['Error'][1:],
            exp_error_series[1:],
            check_names=False,
        )
        assert score == 0.7782945736434108

    def test_only_categorical_columns(self):
        """Test the ``get_score`` method when there are only categorical columns."""
        # Setup
        column_names = ['student_id', 'degree_type', 'gender', 'high_spec', 'work_experience']
        real_data, synthetic_data, metadata = load_demo(modality='single_table')
        table_name = 'student_placements'
        real_data = real_data[table_name]
        synthetic_data = synthetic_data[table_name]

        table_metadata = metadata['tables'][table_name]
        metadata['tables'][table_name]['columns'] = {
            key: val for key, val in table_metadata['columns'].items() if key in column_names
        }

        # Run
        column_pair_trends = ColumnPairTrends()
        score = column_pair_trends.get_score(real_data, synthetic_data, metadata)

        # Assert
        expected_details_dict = {
            'Column 1': [
                'high_spec',
                'high_spec',
                'high_spec',
                'gender',
                'gender',
                'work_experience',
            ],
            'Column 2': [
                'gender',
                'work_experience',
                'degree_type',
                'work_experience',
                'degree_type',
                'degree_type',
            ],
            'Metric': ['ContingencySimilarity'] * 6,
            'Score': [
                0.9209302325581395,
                0.9627906976744186,
                0.6837209302325581,
                0.9302325581395349,
                0.9255813953488372,
                0.9348837209302325,
            ],
            'Real Correlation': [np.nan] * 6,
            'Synthetic Correlation': [np.nan] * 6,
            'Real Association': [np.nan] * 6,
            'Meets Threshold?': pd.Series([True] * 6, dtype='boolean'),
        }
        expected_details = pd.DataFrame(expected_details_dict)
        pd.testing.assert_frame_equal(column_pair_trends.details, expected_details)
        assert score == 0.8930232558139535

    def test_real_association_threshold_filters_pairs(self):
        """Test that low-association pairs are excluded from the score."""
        # Setup
        data = pd.DataFrame({
            'col1': ['A', 'A', 'B', 'B'],
            'col2': ['X', 'Y', 'X', 'Y'],
            'col3': ['M', 'M', 'N', 'N'],
        })
        metadata = {
            'columns': {
                'col1': {'sdtype': 'categorical'},
                'col2': {'sdtype': 'categorical'},
                'col3': {'sdtype': 'categorical'},
            }
        }
        column_pair_trends = ColumnPairTrends()
        column_pair_trends.real_association_threshold = 0.3

        # Run
        score = column_pair_trends.get_score(data, data, metadata)

        # Assert
        expected_details = pd.DataFrame({
            'Column 1': ['col1', 'col1', 'col2'],
            'Column 2': ['col2', 'col3', 'col3'],
            'Metric': ['ContingencySimilarity'] * 3,
            'Score': [np.nan, 1.0, np.nan],
            'Real Correlation': [np.nan, np.nan, np.nan],
            'Synthetic Correlation': [np.nan, np.nan, np.nan],
            'Real Association': [0.0, 1.0, 0.0],
            'Meets Threshold?': pd.Series([False, True, False], dtype='boolean'),
        })
        pd.testing.assert_frame_equal(column_pair_trends.details, expected_details)
        assert score == 1.0

    def test_with_different_indexes(self):
        """Test the property when the real and synthetic data only differ by their indexes."""
        # Setup
        real_data = pd.DataFrame({'A': [1, 2, 3], 'B': ['a', 'b', 'a']}, index=[0, 1, 2])

        synthetic_data = pd.DataFrame({'A': [1, 2, 3], 'B': ['a', 'b', 'a']}, index=[0, 4, 2])

        metadata = {'columns': {'A': {'sdtype': 'numerical'}, 'B': {'sdtype': 'categorical'}}}

        # Run
        column_pair_trends = ColumnPairTrends()
        score = column_pair_trends.get_score(real_data, synthetic_data, metadata)

        # Assert
        assert score == 1.0
