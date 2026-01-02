'''
    UtilFunc.py
'''

import Parameters as param
import numpy as np
import time 

# ====================================================================== #
#           My utility function 
# ====================================================================== #

bShowLog = param.ShowLog  # : 전체 보여주기 옵션


def ShowLog(string , show = False) :
    if bShowLog and show :
        print(string)

def ShowLog_Absolute(input) :
    print(input)

def SaveLog(_message , _filename = "data/result/Log.txt"):
    with open(_filename, 'a') as file:  
        file.write(_message + "\n")  

indention = 0 
def ShowLogIndention(string , UpAndDown , show = False) :
    global indention
    if UpAndDown == 1:
        indention += 4  
    if bShowLog and show :
        print(" " * indention + string)
    if UpAndDown == -1: 
        indention -= 4

def ShowLog2D(inputs,n = 10, show = False) :
    if show is False :
        return 
    
    for input_vec in inputs:
        reshaped_input = np.reshape(input_vec, (n, n))
        print(reshaped_input) 

def ShowLog2D(inputs,nx = 10, ny = 10, show = False) :
    if show is False :
        return 
    
    for input_vec in inputs:
        reshaped_input = np.reshape(input_vec, (nx, ny))
        print(reshaped_input) 

# : 레이어 구성 좀더 자세히 확인해 볼려고..
def ShowLayerDetails(layer, show = False ):
    if show is False :
        return 
    
    config = layer.get_config()
    print(f"Layer Configuration: {config}")

    # 레이어의 가중치와 편향을 출력 - 레이어가 초기화된 후에만 가능
    weights = layer.get_weights()
    print(f"Layer Weights: {weights}")

# : 스페이스 키를 누를 때까지 대기
def CheckEnterKey(message =":::: 확인 후 ===>  Enter  ::::" ) :
    input(message)


# : 시간 측정용 클래스 
class ProgramTimer:
    def __init__(self, filePath):
        self.startTime = 0
        self.endTime = 0
        self.filePath = filePath

    def start(self):
        self.startTime = time.time()

    def end(self):
        self.endTime = time.time()
        self.writeElapsedTimeToFile()

    def calculateElapsedTime(self):
        elapsed_time = self.endTime - self.startTime
        hours = elapsed_time // 3600
        minutes = (elapsed_time % 3600) // 60
        seconds = elapsed_time % 60
        return int(hours), int(minutes), seconds

    def writeElapsedTimeToFile(self):
        hours, minutes, seconds = self.calculateElapsedTime()
        with open(self.filePath, "w") as file:
            file.write(f"프로그램 실행에 걸린 시간: {hours}시간 {minutes}분 {seconds:.2f}초")
            print(f"프로그램 실행에 걸린 시간: {hours}시간 {minutes}분 {seconds:.2f}초")
            print("프로그램 실행 시간이 파일에 기록되었습니다.")

'''
# : 사용 예제
    timer = ProgramTimer("program_runtime.txt")
    timer.start()

    # : 시간 측정을 원하는 코드를 여기에 작성
    for i in range(1000000):
        pass

    timer.end()
'''