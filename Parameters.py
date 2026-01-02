'''
    Parameters.py
'''

Batch_Size          = 8            # << : 
Gamma               = 0.9                
DQN_Max_Learn       = 30000         # << : 50000 기본였는데.. rem 하면서 줄임 
Max_Memory          = 80            # << : 
Save_Model_Interval = 1000

Epsilon             = 1.0 
Epsilon_Min         = 0.0005        # : 0.001 에서 변경.. 랜덤 더 찾아 보라고.. 
Epsilon_Decay       = 0.9999        # : combine q mix 에서 epsilon 계산 식에 사용

Discount            = Gamma         # : 책 네이밍 대로 
Epochs              = DQN_Max_Learn # : 책 소스는 이걸 사용
  

# : state
Action_Count        = 3
Grid_Size           = 10
Width , Height      = 250, 250

Hidden_Layer_Size   = 128 
Learning_Rate       = 0.1           # << :  

Mine                = True

Average_Interval    = 10

Frames              = 1       # : 확인은 10 으로 , 학습은 10000000 으로  
Show_Game           = True         # : 게임 진행 상태 이미지로...
ShowLog             = False         # : 로그 보여주기 

Auto                = True         # : 학습 데이터 로드후 자동 진행 (검증 진행)여부..

Enable_REM          = True          # : REM 학습용 코드 분기 
Agent_Max           = 6            # : REM 에이전트 개수 , Primary 포함 , 생성되는 에이전트 수
Agent_Rate          = 0.6          # : 적용 비율.. -> 5 : 0.6 -> 30%   4:0.8 -> 32% 로 하는게 제일 좋은거 같음.
# Max : Rate 비율
# 5 : 0.6 일때 제일 좋은거 같은데..
# 3 : 1 -> 꽝
# 8 : 0.6 -> 별루 99%
# 4 : 0.6 -> 별루 99%
# 4 : 0.8 -> 

# 이건 테스트용 안씀Agent_Count         = 3             # : 에이전트 3개 만들고 2,3번째 에이전트가 1번째 에이전트의 레이어를 일부 공유하는 방식에 사용