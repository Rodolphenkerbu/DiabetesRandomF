from src.Diabetes import (
    vif,
    y_pred,
    y_test,
    accuracy,
    precision,
    recall,
    f1,
    roc_auc
)

#============================================
# VIF Tests
#============================================

def test_vif_exists():

    assert not vif.empty

def test_vif_column_exists():

    assert "VIF" in vif.columns

#============================================
# Prediction Tests
#============================================

def test_predictions_exist():

    assert len(y_pred) > 0

def test_prediction_length():

    assert len(y_pred) == len(y_test)

#============================================
# Metric Tests
#============================================

def test_accuracy_range():

    assert 0 <= accuracy <= 1

def test_precision_range():

    assert 0 <= precision <= 1

def test_recall_range():

    assert 0 <= recall <= 1

def test_f1_range():

    assert 0 <= f1 <= 1

def test_roc_auc_range():

    assert 0 <= roc_auc <= 1