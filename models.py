from sqlalchemy import Column, Integer, String, Float, DateTime
from datetime import datetime
from database import Base

class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    date = Column(DateTime, default=datetime.utcnow)
    label = Column(String, nullable=False)
    probability = Column(Float, nullable=False)
    image_path = Column(String, nullable=True)
    gradcam_path = Column(String, nullable=True)
