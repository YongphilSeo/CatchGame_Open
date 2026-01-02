'''
    Graph.py
'''


import numpy as np
import matplotlib.pyplot as plt

import pickle       # : loss , reward  저장용
import h5py
import Parameters as param

import tensorflow as tf

TitleFont_Size = 6 
Font_Size = 4
DPI = 400

class Graph() :
    def __init__(self) :
        self.lossHistory = []
        self.rewardHistory = []
        #self.totalRewardHistory = []
        self.winRateHistory = []
        self.averageWinRateHistory = []
        self.stepLossHistory = []


    def addHistory(self, _loss, _reward) :
        self.addLossHistory(_loss) 
        self.addRewardHistory(_reward) 
        self.saveHistory(param.Save_Model_Interval) 

    def addLossHistory(self, _loss) :
        self.lossHistory.append(_loss)

    def addStepLossHistory(self, _steploss) :
        self.stepLossHistory.append(_steploss)

    def addRewardHistory(self, _reward) :
        self.rewardHistory.append(_reward) 

    def addWinRateHistory(self, _winRate) :
        self.winRateHistory.append(_winRate) 

    def addAverageWinRateHistory(self, _averageWinCount) :
        self.averageWinRateHistory.append( (_averageWinCount / param.Average_Interval) *100)  

        '''
        averageWinRate = 0 
        last_check_win_rates = self.winRateHistory[-param.Average_Interval:]
        averageWinRate = sum(last_check_win_rates) / param.Average_Interval
        self.averageWinRateHistory.append(averageWinRate) 
        
        print("마지막 10개 승률의 평균:", averageWinRate)
        print("마지막 10개 승률의 값들:")
        for rate in last_check_win_rates:
            print(rate)
        '''
    def saveHistory(self, _interval) :
        self.saveLossHistory(self, _interval) 
        self.saveRewardHistory(self, _interval) 


    def saveLossHistory(self, _interval) :
        if  len(self.lossHistory) % _interval == 0 :
            filename = f'data/loss_history_{len(self.lossHistory)}.pkl'
            with open(filename, 'wb') as f:
                pickle.dump(self.lossHistory, f)

    def saveStepLossHistory(self, _interval) :
        if  len(self.stepLossHistory) % _interval == 0 :
            filename = f'data/steploss_history_{len(self.stepLossHistory)}.pkl'
            with open(filename, 'wb') as f:
                pickle.dump(self.stepLossHistory, f)

    def saveRewardHistory(self, _interval) :
        if  len(self.rewardHistory) % _interval == 0 :
            filename = f'data/reward_history_{len(self.rewardHistory)}.pkl'
            with open(filename, 'wb') as f:
                pickle.dump(self.rewardHistory, f)
    
    def saveWinRateHistroy(self, _interval) :
        if len(self.winRateHistory) % _interval == 0 :
            filename = f'data/winrate_history_{len(self.winRateHistory)}.pkl'
            with open(filename, 'wb') as f:
                pickle.dump(self.rewardHistory, f)

    # : 맨 마지막에 최종으로 데이터 저장
    def saveHistoryData(self) :
        pass #


    # : loss
    def saveLossHistoryData(self) :
        filename = f'data/result/loss_history.pkl'
        with open(filename, 'wb') as f:
            pickle.dump(self.lossHistory, f)

    # : reward
    def saveRewardHistoryData(self) :
        filename = f'data/result/reward_history.pkl'
        with open(filename, 'wb') as f:
            pickle.dump(self.rewardHistory, f)
    
    # : winRate    
    def saveWinRateHistoryData(self) :
        filename = f'data/result/winrate_history.pkl'
        with open(filename, 'wb') as f:
            pickle.dump(self.winRateHistory, f)

    # : averageWinRate    
    def saveAverageWinRateHistoryData(self) :
        filename = f'data/result/averagewinrate_history.pkl'
        with open(filename, 'wb') as f:
            pickle.dump(self.averageWinRateHistory, f)

    # : step loss
    def saveStepLossHistoryData(self) :
        filename = f'data/result/steploss_history.pkl'
        with open(filename, 'wb') as f:
            pickle.dump(self.stepLossHistory, f)


    def loadHistoryData(self):
        '''
        filename = f'data/result/totalRewardHistory.pkl'
        with open(filename, 'rb') as f:
            self.totalRewardHistory = pickle.load(f)
        '''
    def loadLossHistoryData(self) :
        filename = f'data/result/loss_history.pkl'
        with open(filename, 'rb') as f:
            self.lossHistory = pickle.load(f)
    
    def loadRewardHistoryData(self) :
        filename = f'data/result/reward_history.pkl'
        with open(filename, 'rb') as f:
            self.rewardHistory = pickle.load(f)

    def loadWinRateHistoryData(self) :
        filename = f'data/result/winrate_history.pkl'
        with open(filename, 'rb') as f:
            self.winRateHistory = pickle.load(f)

    def loadAverageWinRateHistoryData(self) :
        filename = f'data/result/averagewinrate_history.pkl'
        with open(filename, 'rb') as f:
            self.averageWinRateHistory = pickle.load(f)

    def loadStepLossHistoryData(self) :
        filename = f'data/result/steploss_history.pkl'
        with open(filename, 'rb') as f:
            self.stepLossHistory = pickle.load(f)

    # Plotting
    def showHistory(self):
        self.showLossHistory() 
        self.showRewardHistory() 
        plt.show()
    
        '''
        plt.figure(figsize=(4, 3), dpi=DPI)
        #plt.subplot(133)
        plt.plot(range(len(self.totalRewardHistory)), self.totalRewardHistory)
        plt.title('Total Reward History')
        plt.xticks(np.arange(0, len(self.totalRewardHistory), step=param.Save_Model_Interval))
        
        plt.show()
        '''
    
    # : for catch game
    def showHistory_catchgame(self) :
        self.showLossHistory()
        self.showWinRateHistory() 
        self.showAverageWinRateHistory()
        self.showStepLossHistory()

    def showHistory_catchgame_AutoPlay(self) :
        self.showWinRateHistory() 
        self.showAverageWinRateHistory()

    def showLossHistory(self) :
        plt.figure(figsize=(4, 3), dpi=DPI)
        #plt.subplot(121)
        plt.plot(range(len(self.lossHistory)), self.lossHistory)
        plt.title('Loss History - Learning')
        plt.xticks(np.arange(0, len(self.lossHistory), step=param.Save_Model_Interval))
        #plt.show()

    def showRewardHistory(self) :
        plt.figure(figsize=(4, 3), dpi=DPI)
        #plt.subplot(132)
        plt.plot(range(len(self.rewardHistory)), self.rewardHistory)
        plt.title('Reward History - Learning')
        plt.xticks(np.arange(0, len(self.rewardHistory), step=param.Save_Model_Interval))
        #plt.show()

    def showWinRateHistory(self) :
        plt.figure(figsize=(4, 3), dpi=DPI)
        plt.plot(range(len(self.winRateHistory)), self.winRateHistory)
        plt.title('WinRate History - Learning')
        plt.xticks(np.arange(0, len(self.winRateHistory), step=param.Save_Model_Interval))

    def showAverageWinRateHistory(self) :
        plt.figure(figsize=(4, 3), dpi=DPI)
        plt.plot(range(len(self.averageWinRateHistory)), self.averageWinRateHistory)
        plt.title('Average WinRate History - Learning')
        plt.xticks(np.arange(0, len(self.averageWinRateHistory)+1, step=param.Save_Model_Interval))
    
    def showStepLossHistory(self) :
        plt.figure(figsize=(4, 3), dpi=DPI)
        #plt.subplot(121)
        plt.plot(range(len(self.stepLossHistory)), self.stepLossHistory)
        plt.title('Step Loss History')
        plt.xticks(np.arange(0, len(self.stepLossHistory), step=param.Save_Model_Interval))
        #plt.show()         

    def makeImage(self):
        self.makeLossImage() 
        self.makeRewardImage()

        '''
        plt.figure(figsize=(4, 3), dpi=DPI)
        plt.plot(range(len(self.totalRewardHistory)), self.totalRewardHistory)
        plt.title('Total Reward History')
        plt.xticks(np.arange(0, len(self.totalRewardHistory), step=param.Save_Model_Interval))
        plt.savefig('data/result/totalRewardHistory.png')  # Save figure as 'totalRewardHistory.png'
        plt.close()  # Close the figure
        '''

    def makeLossImage(self, interval = 10000) :
        plt.figure(figsize=(4, 3), dpi=DPI)
        plt.rcParams.update({
        'axes.titlesize' : TitleFont_Size,  # 타이틀
        'axes.labelsize' : Font_Size,       # x/y 라벨
        'xtick.labelsize': Font_Size,       # x축 눈금
        'ytick.labelsize': Font_Size        # y축 눈금
        })


        plt.plot(range(len(self.lossHistory)), self.lossHistory)
        plt.title('Loss History - Learning')
        #plt.xticks(np.arange(0, len(self.lossHistory), step=param.Save_Model_Interval))
        # : 가로 눈금 위치 설정
        xticks_positions = np.arange(0, len(self.lossHistory), step=param.Save_Model_Interval)
        # : 눈금 라벨을 10000 단위로 표시 (예: 10000, 20000, …)
        xticks_labels = [str(pos) if pos % interval == 0 else '' for pos in xticks_positions]
        plt.xticks(xticks_positions, xticks_labels)
        plt.yticks(fontsize=Font_Size) 

        plt.tight_layout()
        plt.savefig('data/result/lossHistory.png', dpi=DPI, bbox_inches='tight', pad_inches=0.1)  # Save figure as 'lossHistory.png'
        plt.close()  # Close the figure

    def makeRewardImage(self,interval = 10000) :
        plt.figure(figsize=(4, 3), dpi=DPI)
        plt.rcParams.update({
        'axes.titlesize' : TitleFont_Size,  # 타이틀
        'axes.labelsize' : Font_Size,       # x/y 라벨
        'xtick.labelsize': Font_Size,       # x축 눈금
        'ytick.labelsize': Font_Size        # y축 눈금
        })

        plt.plot(range(len(self.rewardHistory)), self.rewardHistory)
        plt.title('Reward History - Learning')
        #plt.xticks(np.arange(0, len(self.rewardHistory), step=param.Save_Model_Interval))
        # : 가로 눈금 위치 설정
        xticks_positions = np.arange(0, len(self.rewardHistory), step=param.Save_Model_Interval)
        # : 눈금 라벨을 10000 단위로 표시 (예: 10000, 20000, …)
        xticks_labels = [str(pos) if pos % interval == 0 else '' for pos in xticks_positions]
        plt.xticks(xticks_positions, xticks_labels)
        plt.yticks(fontsize=Font_Size) 
                
        plt.tight_layout()
        plt.savefig('data/result/rewardHistory.png', dpi=DPI, bbox_inches='tight', pad_inches=0.1)  # Save figure as 'rewardHistory.png'
        plt.close()  # Close the figure

    def makeWinRateImage(self, interval = 10000) :
        plt.figure(figsize=(4, 3), dpi=DPI)
        plt.rcParams.update({
        'axes.titlesize' : TitleFont_Size,  # 타이틀
        'axes.labelsize' : Font_Size,       # x/y 라벨
        'xtick.labelsize': Font_Size,       # x축 눈금
        'ytick.labelsize': Font_Size        # y축 눈금
        })

        plt.plot(range(len(self.winRateHistory)), self.winRateHistory)
        plt.title('WinRate History - Learning')
        #plt.xticks(np.arange(0, len(self.winRateHistory), step=param.Save_Model_Interval))
        # # 최대 y축을 100으로 제한
        # max_y = 100
        # plt.ylim(0, max_y)

        # : 가로 눈금 위치 설정
        xticks_positions = np.arange(0, len(self.winRateHistory), step=param.Save_Model_Interval)
        
        # : 눈금 라벨을 10000 단위로 표시 (예: 10000, 20000, …)
        xticks_labels = [str(pos) if pos % interval == 0 else '' for pos in xticks_positions]
        plt.xticks(xticks_positions, xticks_labels)
        plt.yticks(fontsize=Font_Size) 
              
        plt.tight_layout()
        plt.savefig('data/result/winRateHistory.png', dpi=DPI, bbox_inches='tight', pad_inches=0.1) 
        plt.close()  # Close the figure

    def makeAverageWinRateImage(self,interval = 10000) :
        plt.figure(figsize=(4, 3), dpi=DPI)
        plt.rcParams.update({
        'axes.titlesize' : TitleFont_Size,  # 타이틀
        'axes.labelsize' : Font_Size,       # x/y 라벨
        'xtick.labelsize': Font_Size,       # x축 눈금
        'ytick.labelsize': Font_Size        # y축 눈금
        })
        
        x_values = [i * param.Average_Interval for i in range(len(self.averageWinRateHistory))]
        plt.plot(x_values, self.averageWinRateHistory)
        
        plt.title('Average WinRate History - Learning')
        
        # max_y = 100
        # plt.ylim(0, max_y)
        #tick_interval = param.Save_Model_Interval / param.Average_Interval
        # : 가로 눈금 위치 설정
        xticks_positions = np.arange(0, param.Average_Interval * len(self.averageWinRateHistory) + 1, step=param.Save_Model_Interval)
        # : 눈금 라벨을 10000 단위로 표시 (예: 10000, 20000, …)
        xticks_labels = [str(pos) if pos % interval == 0 else '' for pos in xticks_positions]
        plt.xticks(xticks_positions, xticks_labels)
        plt.yticks(fontsize=Font_Size) 
     
        plt.tight_layout()
        plt.savefig('data/result/averageWinRateHistory.png', dpi=DPI, bbox_inches='tight', pad_inches=0.1) 
        plt.close()  # Close the figure

    def makeStepLossImage(self, interval= 10000) :
        plt.figure(figsize=(4, 3), dpi=DPI)
        plt.rcParams.update({
        'axes.titlesize' : TitleFont_Size,  # 타이틀
        'axes.labelsize' : Font_Size,       # x/y 라벨
        'xtick.labelsize': Font_Size,       # x축 눈금
        'ytick.labelsize': Font_Size        # y축 눈금
        })

        plt.plot(range(len(self.stepLossHistory)), self.stepLossHistory)
        plt.title('Step Loss History - Learning')
        #plt.xticks(np.arange(0, len(self.stepLossHistory), step=param.Save_Model_Interval))
        # : 가로 눈금 위치 설정
        xticks_positions = np.arange(0, len(self.stepLossHistory) , step=param.Save_Model_Interval*(param.Grid_Size-1))
        # : 눈금 라벨을 10000 단위로 표시 (예: 10000, 20000, …)
        xticks_labels = [str(pos//(param.Grid_Size-1)) if (pos//(param.Grid_Size-1)) % interval == 0 else '' for pos in xticks_positions]
        plt.xticks(xticks_positions, xticks_labels)
        plt.yticks(fontsize=Font_Size) 

        plt.tight_layout()
        plt.savefig('data/result/steplossHistory.png', dpi=DPI, bbox_inches='tight', pad_inches=0.1)  # Save figure as 'step lossHistory.png'
        plt.close()  # Close the figure

    def makeWinRateImage_AutoPlay(self,interval = 10000) :
        plt.figure(figsize=(4, 3), dpi=DPI)
        plt.rcParams.update({
        'axes.titlesize' : TitleFont_Size,  # 타이틀
        'axes.labelsize' : Font_Size,       # x/y 라벨
        'xtick.labelsize': Font_Size,       # x축 눈금
        'ytick.labelsize': Font_Size        # y축 눈금
        })

        plt.plot(range(len(self.winRateHistory)), self.winRateHistory)
        # # y축 0~100 고정
        # plt.ylim(0, 100)

        # # 표시될 y틱만 0~100 사이로 필터
        # yticks = plt.yticks()[0]
        # yticks = yticks[yticks <= 100]
        # plt.yticks(yticks)


        plt.title('WinRate History - AutoPlay Verification')
        #plt.xticks(np.arange(0, len(self.winRateHistory), step=param.Save_Model_Interval))
        # : 가로 눈금 위치 설정
        xticks_positions = np.arange(0, len(self.winRateHistory), step=param.Save_Model_Interval)
        # : 눈금 라벨을 10000 단위로 표시 (예: 10000, 20000, …)
        xticks_labels = [str(pos) if pos % interval == 0 else '' for pos in xticks_positions]
        plt.xticks(xticks_positions, xticks_labels)
        plt.yticks(fontsize=Font_Size) 

        plt.tight_layout()    
        plt.savefig('data/result/winRateHistory_AutoPlay.png', dpi=DPI, bbox_inches='tight', pad_inches=0.1) 
        plt.close()  # Close the figure

    def makeAverageWinRateImage_AutoPlay(self,interval = 10000) :
        plt.figure(figsize=(4, 3), dpi=DPI)
        plt.rcParams.update({
        'axes.titlesize' : TitleFont_Size,  # 타이틀
        'axes.labelsize' : Font_Size,       # x/y 라벨
        'xtick.labelsize': Font_Size,       # x축 눈금
        'ytick.labelsize': Font_Size        # y축 눈금
        })

        x_values = [i * param.Average_Interval for i in range(len(self.averageWinRateHistory))]
        plt.plot(x_values, self.averageWinRateHistory)
        # # y축 0~100 고정
        # plt.ylim(0, 100)

        # # 표시될 y틱만 0~100 사이로 필터
        # yticks = plt.yticks()[0]
        # yticks = yticks[yticks <= 100]
        # plt.yticks(yticks)
        
        plt.title('Average WinRate History - AutoPlay Verification')
        # : 눈금 간격 조정
        #tick_interval = param.Save_Model_Interval / param.Average_Interval
        #plt.xticks(np.arange(0, param.Average_Interval * len(self.averageWinRateHistory), step=param.Save_Model_Interval))
        # : 가로 눈금 위치 설정
        xticks_positions = np.arange(0, param.Average_Interval * len(self.averageWinRateHistory) + 1, step=param.Save_Model_Interval)
        # : 눈금 라벨을 10000 단위로 표시 (예: 10000, 20000, …)
        xticks_labels = [str(pos) if pos % interval == 0 else '' for pos in xticks_positions]
        plt.xticks(xticks_positions, xticks_labels)
        plt.yticks(fontsize=Font_Size) 

        plt.tight_layout()
        plt.savefig('data/result/averageWinRateHistory_AutoPlay.png', dpi=DPI, bbox_inches='tight', pad_inches=0.1)
        plt.close()  # Close the figure

    def makeImage_catchgame(self) :
        self.makeLossImage()
        self.makeWinRateImage() 
        self.makeAverageWinRateImage()
        self.makeStepLossImage()

    def makeImage_catchgame_AutoPlay(self) :
        self.makeWinRateImage_AutoPlay()
        self.makeAverageWinRateImage_AutoPlay() 

    def Generate_Graph(self) : 
        graph = Graph() 
        graph.loadHistoryData() # : 지금은 아무것도 안함.
        graph.showHistory() #: 보여주기
        graph.makeImage()  # : 파일로 만들기

   

# : 별도로 dqn-learning train 데이터 생성을 위해
if __name__ == "__main__":
    print('=======================================================')
    print('==                   그래프 만들기                    ==')
    print('=======================================================')
    
    graph = Graph()
    graph.Generate_Graph()

    print('=======================================================')
    print('==                       완료                        ==')
    print('=======================================================')