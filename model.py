import pickle 
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field,StrictStr,field_validator
with open("spam_model.pkl","rb") as f:
    model=pickle.load(f)

app=FastAPI()
class email(BaseModel):
    emails:StrictStr=Field(...,description="please enter email",max_length=200)
    @field_validator("emails")
    @classmethod
    def validate(cls,value):
        value=value.strip()
        if not value:
            raise ValueError("message cannot be empty")
        if not any(char.isalpha() for char in value):
            raise ValueError("email must contain alphabetic characters")
        if len(value.split())<3:
            raise ValueError("message must contain atleast 3 words")
        return value

@app.post("/emails")
def classify(data:email):
    pred=model.predict([data.emails])
    if pred[0]==1:
        result="spam email"
    else:
        result="not a spam email"
    return {"prediction":result}

