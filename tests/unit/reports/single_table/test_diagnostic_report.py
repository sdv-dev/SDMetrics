import re
import sys

import pandas as pd
import pytest

from sdmetrics.demos import load_demo
from sdmetrics.reports import DiagnosticReport
from sdmetrics.reports.single_table._properties import DataValidity, Structure


class TestDiagnosticReport:
    def test_warns_on_import(self):
        """Test that importing the deprecated report produces a warning."""
        # Setup
        expected_warning = re.escape(
            'The single table diagnostic report is deprecated. Please use the DiagnosticReport '
            "from 'sdmetrics.reports' instead."
        )
        sys.modules.pop('sdmetrics.reports.single_table.diagnostic_report', None)

        # Run and Assert
        with pytest.warns(FutureWarning, match=expected_warning):
            from sdmetrics.reports.single_table import DiagnosticReport
        assert DiagnosticReport.__name__ == 'DiagnosticReport'

    @pytest.mark.filterwarnings(
        'ignore:The single table diagnostic report is deprecated:FutureWarning'
    )
    def test___init__(self):
        """Test the ``__init__`` method."""
        # Run
        from sdmetrics.reports.single_table import DiagnosticReport

        report = DiagnosticReport()

        # Assert
        assert report._overall_score is None
        assert report.is_generated is False
        assert isinstance(report._properties['Data Validity'], DataValidity)
        assert isinstance(report._properties['Data Structure'], Structure)


class TestUnifiedDiagnosticReportGetProperties:
    """Regression tests for unified ``DiagnosticReport.get_properties`` (GH#978)."""

    @pytest.mark.parametrize('constraints', [None, []])
    def test_get_properties_single_table_omits_constraint_validity_without_constraints(
        self, constraints
    ):
        """Constraint Validity must be omitted when no constraints are provided (GH#978)."""
        real_data, synthetic_data, metadata = load_demo(modality='single_table')
        report = DiagnosticReport()
        report.generate(real_data, synthetic_data, metadata, constraints, verbose=False)

        properties = report.get_properties()

        expected = pd.DataFrame({
            'Property': ['Data Validity', 'Data Structure'],
            'Score': [1.0, 1.0],
        })
        pd.testing.assert_frame_equal(properties, expected)
        assert 'Constraint Validity' not in properties['Property'].values
        assert not properties['Score'].isna().any()


@pytest.mark.parametrize('constraints', [None, []])
def test_get_properties_multi_table_omits_constraint_validity_without_constraints(constraints):
    """Multi-table diagnostic report also omits Constraint Validity without constraints."""
    real_data, synthetic_data, metadata = load_demo(modality='multi_table')
    report = DiagnosticReport()
    report.generate(real_data, synthetic_data, metadata, constraints, verbose=False)

    properties = report.get_properties()

    assert 'Constraint Validity' not in properties['Property'].values
    assert not properties['Score'].isna().any()
    assert 'Relationship Validity' in properties['Property'].values
