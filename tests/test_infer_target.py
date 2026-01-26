import pandas as pd
from student_scores.data import infer_target
def test_infer():
    tr = pd.DataFrame({"id":[1,2],"score":[10,20],"feat":[1,2]})
    te = pd.DataFrame({"id":[1,2],"feat":[1,2]})
    assert infer_target(tr,te) == "score"
