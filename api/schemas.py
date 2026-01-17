from pydantic import BaseModel
from typing import List
from pydantic import BaseModel
from typing import Optional

class PredictionInput(BaseModel):
    features: List[float]

class PredictionOutput(BaseModel):
    model_used: str
    prediction: float | int | List[int]


class StudentInput(BaseModel):
    student_id: int
    age: int
    gender: str
    course: str
    study_hours: float
    class_attendance: float
    internet_access: str
    sleep_hours: float
    sleep_quality: str
    study_method: str
    facility_rating: str
    exam_difficulty: str

class UnsupervisedInput(BaseModel):
    # mêmes champs que le dataset (sans exam_score)
    student_id: int
    age: int
    gender: str
    course: str
    study_hours: float
    class_attendance: float
    internet_access: str
    sleep_hours: float
    sleep_quality: str
    study_method: str
    facility_rating: str
    exam_difficulty: str

class UnsupervisedOutput(BaseModel):
    model_used: str
    cluster: int