#Converts the videos to mp3
import subprocess
import os

files=os.listdir("videos")
# print(files)

for file in files:
    # print(file)
    tutorial_number= file.split(" #")[1].split(".")[0]
    file_name=file.split("_")[0]
    print(tutorial_number, file_name)
    subprocess.run(["ffmpeg","-i",f"videos/{file}",f"audios/{tutorial_number}_{file_name}.mp3"])
    
    