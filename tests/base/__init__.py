"""Tests for base-level functionality of the package"""

import pytest

# `household_twins` is not named `test_*`, so pytest rewrites its assertions only when told to, and the
# tolerance comparisons every twin claim in this directory is made through sit in it. Without this the
# gap a failing claim measured is not in the report, and the magnitude is the diagnosis: 1e-11 and `NaN`
# are different failures.
pytest.register_assert_rewrite("tests.base.household_twins")
