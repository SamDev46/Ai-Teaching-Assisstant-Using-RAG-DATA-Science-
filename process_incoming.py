import requests
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib

df=joblib.load('embeddings.joblib')

def create_embedding(text_list):
    r=requests.post("http://localhost:11434/api/embed",json={
        "model":"bge-m3",
        "input":text_list
    })
    embedding=r.json()['embeddings']
    return embedding


def inference(prompt):
    r=requests.post("http://localhost:11434/api/generate",json={
        # "model":"deepseek-r1",
        "model":"llama3.2",
        "prompt":prompt,
        "stream":False
    })
    response=r.json()
    return response


incoming_query=input("Ask a Question: ") # how to style with css
ques_embedding = create_embedding([incoming_query])[0]
# print(ques_embedding)



# print(np.vstack(df['embedding'].values))
# print(np.vstack(df['embedding']).shape)

# Find similarities of ques embeddings with other embeddings
similarities=cosine_similarity(np.vstack(df['embedding']),[ques_embedding]).flatten()
# print (similarities)
top_results=5
max_idx=similarities.argsort()[::-1][0:top_results]
# print(max_idx)

new_df=df.loc[max_idx]
# print(new_df[["title","number","text"]])

prompt=f''' I am teaching web development in Sigma web development course. Here are video subtitle chunks containing video title. video number, start time in seconds,
end time in seconds, the text at that time:
{new_df[["title","number","start","end","text"]].to_json(orient="records")}
---------------------------
"{incoming_query}"
User asked this question realted to the video chunks, you have to answer in a human way, where and how much
content is taught where (in which video and at what timestamp) and guide the user to go to that 
particular video. If user asks unrelated question, tell him that you can only answer
questions related to the course.
'''

# save prompt
with open ("prompt.txt","w") as f:
    f.write(prompt)


response=inference(prompt)["response"]
print(response)

# save response    
with open ("response.txt","w") as f:
    f.write(response)
# for index, item in new_df.iterrows():
#     print(index, item["title"],item["number"],item["text"],item["start"],item["end"])