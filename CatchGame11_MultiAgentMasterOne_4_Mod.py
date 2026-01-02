'''
    Network-weight referring and Merging - Enhanced REM

'''

import pygame
import random

import tensorflow as tf 
import numpy as np 
from keras.models import Sequential
from keras.layers import Dense , Flatten , Conv2D
from keras.optimizers import SGD
from tensorflow.keras.optimizers import legacy
from keras.models import load_model 
from keras.callbacks import EarlyStopping   # << : method 1)
# >> : model 2 )
from keras.layers import Dropout
from keras.optimizers import RMSprop
from keras.callbacks import ReduceLROnPlateau
# << : 

import Graph as gr
import Parameters as param
import UtilFunc as util
import math
import os

# : >> sound 
import ctypes
import winsound
# : << 


WHITE = (255,255,255) 
FRUIT_COLOR = (255,0,0) 
BASKET_COLOR = (0,255,0)
CATCH_COLOR = (0,0,255)
TEXT_COLOR = (0,0,0)
gamma = param.Gamma 
maxMemory = param.Max_Memory 
actionCount = param.Action_Count     # 0: stay, 1: move left, 2: move right

# : Function to generate a random float between s and e
def randf(s, e):
    util.ShowLogIndention("====   ::randf", 0, True)
    return (float(random.randrange(0, (e - s) * 9999)) / 10000) + s


if param.Enable_REM and not param.Auto :
    def truncated_normal_intializer(stddev): 
        return tf.keras.initializers.TruncatedNormal(mean=0.0, stddev=stddev)
else :
    def truncated_normal_intializer(stddev): 
        util.ShowLogIndention("====   ::truncated_normal_intializer", 0, True)   
        return tf.keras.initializers.TruncatedNormal(mean=0.0, stddev=stddev, seed=None)


def mse_loss(y_pred, y):  # : MSE loss function
    util.ShowLogIndention("====   ::mse_loss", 0, True)
    return tf.reduce_sum(tf.square(y - y_pred)) / (2 * param.Batch_Size)


if param.Enable_REM :
    class DQN(tf.keras.Model):
        def __init__(self, initializer_seed=None):
            util.ShowLogIndention(">>>>   DQN::__init__", 1, True)
            super(DQN, self).__init__()
            
            # >> :
            self.layers_list = []
            self.layers_list.append(  tf.keras.layers.Dense(param.Hidden_Layer_Size,
                                                        activation='relu',
                                                        kernel_initializer=truncated_normal_intializer(1.0 / math.sqrt(float(param.Grid_Size*param.Grid_Size))),
                                                        bias_initializer=truncated_normal_intializer(0.01)) )
            self.layers_list.append(  tf.keras.layers.Dense(param.Hidden_Layer_Size,
                                                        activation='relu',
                                                        kernel_initializer=truncated_normal_intializer(1.0 / math.sqrt(float(param.Hidden_Layer_Size))),
                                                        bias_initializer=truncated_normal_intializer(0.01)) )
            self.layers_list.append(  tf.keras.layers.Dense(param.Action_Count,
                                                        activation=None,
                                                        kernel_initializer=truncated_normal_intializer(1.0 / math.sqrt(float(param.Hidden_Layer_Size))),
                                                        bias_initializer=truncated_normal_intializer(0.01)) )
            # << :

        def call(self, x): 
            for layer in self.layers_list:
                x = layer(x)
            return tf.squeeze(x)
else :
    class DQN(tf.keras.Model):
        
        def __init__(self):
            util.ShowLogIndention(">>>>   DQN::__init__", 1, True)
            super(DQN, self).__init__()
            
            self.hidden_layer_1 =  tf.keras.layers.Dense(param.Hidden_Layer_Size,
                                                        activation='relu',
                                                        kernel_initializer=truncated_normal_intializer(1.0 / math.sqrt(float(param.Grid_Size*param.Grid_Size))),
                                                        bias_initializer=truncated_normal_intializer(0.01))
            
            self.hidden_layer_2 =  tf.keras.layers.Dense(param.Hidden_Layer_Size,
                                                        activation='relu',
                                                        kernel_initializer=truncated_normal_intializer(1.0 / math.sqrt(float(param.Hidden_Layer_Size))),
                                                        bias_initializer=truncated_normal_intializer(0.01))

            self.output_layer =  tf.keras.layers.Dense(param.Action_Count,
                                                        activation=None,
                                                        kernel_initializer=truncated_normal_intializer(1.0 / math.sqrt(float(param.Hidden_Layer_Size))),
                                                        bias_initializer=truncated_normal_intializer(0.01))

        def call(self, x):  
            H1_output = self.hidden_layer_1(x)
            H2_output = self.hidden_layer_2(H1_output)
            output_layer = self.output_layer(H2_output)
            return tf.squeeze(output_layer)  # : return Q-value 
# << : end if

class ReplayMemory:
    def __init__(self, gridSize, maxMemory, discount):
        self.maxMemory = maxMemory
        self.gridSize = gridSize
        self.state_size = self.gridSize * self.gridSize
        self.discount = discount
        self.inputState = np.empty((self.maxMemory, self.state_size), dtype = np.float32)  
        self.actions = np.zeros(self.maxMemory, dtype = np.uint8)
        self.nextState = np.empty((self.maxMemory, self.state_size), dtype = np.float32)   
        self.gameOver = np.empty(self.maxMemory, dtype = bool)
        self.rewards = np.empty(self.maxMemory, dtype = np.int8) 
        self.count = 0
        self.current = 0

    def remember(self, currentState, action, reward, nextState, gameOver):
        self.actions[self.current] = action
        self.rewards[self.current] = reward
        self.inputState[self.current, ...] = currentState
        self.nextState[self.current, ...] = nextState
        self.gameOver[self.current] = gameOver
        self.count = max(self.count, self.current + 1)
        self.current = (self.current + 1) % self.maxMemory

    def getBatch(self, DQN_model, batch_size, num_actions, state_size):

        memoryLength = self.count
        chosenBatchSize = min(batch_size, memoryLength)

        inputs = np.zeros((chosenBatchSize, state_size))
        targets = np.zeros((chosenBatchSize, num_actions))

        util.ShowLogIndention("====   for chosenBatchSize", 1, True)
        for i in range(chosenBatchSize):
            randomIndex = random.randrange(0, memoryLength)
            current_inputState = np.reshape(self.inputState[randomIndex], (1, self.state_size)) 
            target = DQN_model(current_inputState).numpy()
            current_nextState = np.reshape(self.nextState[randomIndex], (1, self.state_size))  
            nextStateQ = DQN_model(current_nextState).numpy()
            nextStateMaxQ = np.amax(nextStateQ)

            if (self.gameOver[randomIndex] == True):
                target[self.actions[randomIndex]] = self.rewards[randomIndex]
            else:
                target[self.actions[randomIndex]] = self.rewards[randomIndex] + self.discount * nextStateMaxQ

            inputs[i] = current_inputState
            targets[i] = target

        return inputs.astype('float32'), targets.astype('float32')

optimizer = legacy.SGD(learning_rate = param.Learning_Rate)

# >> : REM ==============================================================================
class Agent :
    def __init__(self,  initializer_seed=None) :
        self.model = self.build_model(initializer_seed)
        self.model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    def build_model(self, initializer_seed=None) :
        model = DQN(initializer_seed) 
        return model 
    
    def get_model(self, initializer_seed=None) :
        if self.model is None : 
            self.model = self.build_model(initializer_seed) 
        return self.model 
    
    def get_q_values(self, state):
        return self.model.predict(state)

if param.Auto:
    DQN_model = DQN()  # : Used only for validating training results in REM

# << : REM ==============================================================================

def train_step(model, x, y):
    with tf.GradientTape() as tape: 
        y_pred = model(x,training=True) 
        loss = mse_loss(y_pred, y) 
    gradients = tape.gradient(loss, model.trainable_variables)  
    optimizer.apply_gradients(zip(gradients, model.trainable_variables)) 

class CatchEnvironment():
    def __init__(self, gridSize):
        self.gridSize = gridSize
        self.state_size = self.gridSize * self.gridSize
        self.state = np.empty(3, dtype = np.uint8) 

    def observe(self):
        canvas = self.drawState()
        canvas = np.reshape(canvas, (-1,self.state_size))
        return canvas.astype('float32')

    def drawState(self):
        canvas = np.zeros((self.gridSize, self.gridSize))
        canvas[self.state[0]-1, self.state[1]-1] += 1  
        canvas[self.gridSize-1, self.state[2] -1] += 2 
        return canvas        

    def reset(self):
        initialFruitColumn = random.randrange(1, self.gridSize + 1)  # : Ensure value ranges from 1 to gridSize
        initialBucketPosition = random.randrange(1, self.gridSize + 1)
        self.state = np.array([0, initialFruitColumn, initialBucketPosition])  # : fruit starts at row 0; then fruit column and basket column positions
        return self.getState()
    
    def getState(self):
        stateInfo = self.state  # : Information initialized in reset(): fruit and basket positions
        fruit_row = stateInfo[0]  # : fruit row position
        fruit_col = stateInfo[1]  # : fruit column position
        basket = stateInfo[2]     # : Basket column position
        return fruit_row, fruit_col, basket

    def getReward(self):
        fruitRow, fruitColumn, basket = self.getState()
        if fruitRow == self.gridSize - 1:
            if abs(fruitColumn - basket) == 0:
                return 1
            else:  # : Return -1 reward if the fruit is not caught
                return -1
        else:  # : Return 0 reward for neutral state before the fruit hits the bottom
            return 0

    def isGameOver(self):
        if self.state[0] == self.gridSize - 1:   # : Continue rendering until the fruit and basket positions match
            return True
        else:
            return False

    def updateState(self, action):
        move = 0
        if action == 0:
            move = -1
        elif action == 1:
            move = 0
        elif action == 2:
            move = 1
        fruitRow, fruitColumn, basket = self.getState()
        newBasket = min(max(1, basket + move), self.gridSize)  # : Clamp basket position between 1 and gridSize
        fruitRow = fruitRow + 1  # : Move the fruit down one row per action
        self.state = np.array([fruitRow, fruitColumn, newBasket])

    def act(self, action):
        self.updateState(action) 
        reward = self.getReward()
        gameOver = self.isGameOver()
        return self.observe(), reward, gameOver, self.getState()

class CatchGame :
    def __init__(self, _auto=False) :
        pygame.init()
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(None, 24)
        self.width , self.height = param.Width , param.Height
        self.screen = pygame.display.set_mode((self.width, self.height))
        self.gridSize = param.Grid_Size 
        self.cellSize = self.width // self.gridSize
        self.livesMax = param.Epochs # : param.DQN_Max_Learn 
        self.fruitRadius = self.cellSize // 4 
        self.fruitPosition = [random.randint(0, self.gridSize - 1), 0]  # : Fix y-coordinate at 0
        self.basketPosition = self.gridSize // 2  # : Fix x-coordinate; y-coordinate fixed
        self.bRandomPlayer = False
        self.bShowGame = param.Show_Game
        self.frames = param.Frames
        self.auto = _auto  # << :
        self.epsilon = param.Epsilon  # : Initial epsilon value for the epsilon-greedy strategy (starts at 1)
        self.epsilonMinimumValue = param.Epsilon_Min  # : Minimum epsilon value (decay will not go below this)
        self.num_actions = param.Action_Count  # : Number of actions available to the agent (move left, stay, move right)
        self.num_epochs = param.Epochs  # : Number of training epochs
        self.hidden_size = param.Hidden_Layer_Size  # : Number of nodes in the hidden layer
        self.maxMemory = param.Max_Memory  # : Size of the replay memory
        self.batch_size = param.Batch_Size  # : Batch size for training
        self.gridSize = param.Grid_Size  # : Size of the game grid (10x10 by default)
        self.state_size = param.Grid_Size * param.Grid_Size  # : State dimension (gridSize × gridSize)
        self.discount = param.Gamma  # : Discount factor γ
        self.learning_rate = param.Learning_Rate  # : Learning rate

        self.basketColor = BASKET_COLOR 
    
        # >> : REM ================================================================================
        self.agents = [Agent() for _ in range(param.Agent_Max)]  # : When all model parameters are identical
        self.masterAgent = self.agents[0]  # : Use the first-created agent as the master
        # : Set up checkpoint managers for each agent
        self.ckpt_managers = self.setup_checkpoint_managers()
        # << : REM ================================================================================
    
        if self.auto:
            self.ckpt = tf.train.Checkpoint(model=DQN_model)
            self.ckpt_manager = tf.train.CheckpointManager(
                self.ckpt,
                directory=os.getcwd() + "/data/result/",
                max_to_keep=5,
                checkpoint_name='model.ckpt'
            )
            self.loadModel()
            self.frames = param.Frames  # : Speed set for visual observation


        self.saved_states = []      # << : Check Error State 
        self.initGame()
    
    # >> : REM ========================================================================
    # : Create checkpoint managers
    def setup_checkpoint_managers(self):
        managers = []
        for idx, agent in enumerate(self.agents):
            checkpoint = tf.train.Checkpoint(model=agent.model)
            manager = tf.train.CheckpointManager(
                checkpoint,
                directory=os.getcwd() + f"/data/result/agent_{idx+1}",
                max_to_keep=param.Epochs,
                checkpoint_name='model.ckpt'
            )
            managers.append(manager)
        return managers

    # : Save all checkpoints
    def save_checkpoints(self):
        for idx, manager in enumerate(self.ckpt_managers):
            save_path = manager.save(checkpoint_number=idx+1)
            print(f"The {idx+1}th parameter has been saved to the {save_path} path.")

    # : Save intermediate checkpoints
    def save_checkpoints_ing(self, loopCount: int):
        for idx, manager in enumerate(self.ckpt_managers):
            save_path = manager.save(checkpoint_number=loopCount)
            print(f"The {loopCount}th parameter of the {idx+1}th agent has been saved to the {save_path} path.")



    # : Combine Q-values
    def get_combine_q_values(self):
        # : Select a random action (one of 0, 1, 2)
        action = random.randrange(0, self.num_actions)

        # : Create one-hot encoding vector for the selected action
        eq = np.zeros(self.num_actions)
        eq[action] = 1

        # : Randomly sample a subset of agents based on Agent_Rate
        selected_agents = random.sample(self.agents, int((param.Agent_Max-1) * param.Agent_Rate)) # : -1 별의미가 없긴 하다. 해도 그만 안해도 그만 

        # : Generate random weights for the selected agents and normalize them
        weights = np.random.random(len(selected_agents))
        weights /= np.sum(weights)  # Normalize weights so they sum to 1

        # : Calculate Q-values for each selected agent
        q_values_list = [agent.model(self.currentState).numpy() for agent in selected_agents]

        # : Apply weights to each agent's Q-values and add epsilon noise
        weighted_q_values = [q * w + eq * self.epsilon for q, w in zip(q_values_list, weights)]

        # : Compute the average of the weighted Q-values
        combined_q_values = np.mean(weighted_q_values, axis=0)

        # : Decay epsilon to adjust exploration vs. exploitation
        if self.epsilon > self.epsilonMinimumValue:
            self.epsilon = self.epsilon * param.Epsilon_Decay

        return combined_q_values
    # << : REM ========================================================================
        

    def initGame(self):
        self.fruitPosition = [random.randint(0, self.gridSize - 1), 0]
        self.basketPosition = self.gridSize // 2
        self.lives = self.livesMax  # : Lives
        self.catchCount = 0         # : Score
        self.env = CatchEnvironment(self.gridSize)
        self.memory = ReplayMemory(self.gridSize, self.maxMemory, self.discount)
        self.winCount = 0
        self.averageWinCount = 0
        self.continuousCount = 0

    def loadModel(self):
        if self.ckpt_manager.latest_checkpoint : 
            self.ckpt.restore(self.ckpt_manager.latest_checkpoint)

    def resetGame(self) :
        self.initGame() 
        
    def renderGame(self, _frames) :
        if self.bShowGame is False :
            return 
        self.screen.fill(WHITE) 
        pygame.draw.circle(self.screen, FRUIT_COLOR , 
            (self.fruitPosition[0] * self.cellSize + self.cellSize // 2 , 
            self.fruitPosition[1] * self.cellSize + self.cellSize // 2 ) ,
            self.fruitRadius)
        pygame.draw.rect(self.screen, BASKET_COLOR , 
                (self.basketPosition * self.cellSize , 
                (self.gridSize -1) * self.cellSize , 
                self.cellSize , self.cellSize))
        livesText = self.font.render(f"Lives: {self.lives}", True , TEXT_COLOR)
        catchCountText = self.font.render(f"Catch: {self.catchCount}", True , TEXT_COLOR)
        self.screen.blit(livesText , (10, self.height - 20 )) 
        text_width , text_height = catchCountText.get_width() , catchCountText.get_height() 
        x = (self.width - text_width ) // 2 
        self.screen.blit(catchCountText , (x, 5))

        pygame.display.flip() 
        pygame.event.pump()
        self.clock.tick(_frames) 

    def updateState(self) :   
        action = self.getAction()
        self.updateBasketPosition(action) 
        self.updateFruitPosition()         

    def updateState_Method(self):
        # >> : REM ==============================================================================
        # : Determine action for the current state
        action = self.getAction_Method_REM()
        # << : REM ==============================================================================
        nextState, reward, gameOver, stateInfo = self.env.act(action)   
        if (reward == 1):
            self.catchCount = self.winCount = self.winCount + 1
            self.averageWinCount += 1 
            self.basketColor = CATCH_COLOR
        else :
            self.basketColor = BASKET_COLOR
        self.memory.remember(self.currentState, action, reward, nextState, gameOver)
        self.currentState = nextState
        return gameOver , stateInfo 

    # >> : REM ==============================================================================
    def batch_train_step(self):  # : Perform batch-size training per step using replay memory
        total_loss = 0  # : Initialize variable to accumulate total loss

        # : Train only the master agent
        # : Retrieve inputs and targets from memory for training: (masterAgent.model, batch_size, num_actions, state_size)
        inputs, targets = self.memory.getBatch(self.masterAgent.model, self.batch_size, self.num_actions, self.state_size)
        
        # : Train using the current agent model, compute loss, and store it in loss_print
        _, loss_print = train_step(self.masterAgent.model, inputs, targets), mse_loss(self.masterAgent.model(inputs), targets)
        
        # : Record per-step loss in the graph (adjust as needed for example code)
        graph.addStepLossHistory(loss_print)
        
        # : Update total_loss by adding the current loss
        total_loss += loss_print

        self.err += total_loss / len(self.agents)  # : Add average loss to cumulative error for tracking overall performance

        self.update_Agent_Weights(self.masterAgent, self.agents)  # : Share weights between agents

    # : Weight Referring & Merging
    def update_Agent_Weights(self, masterAgent, agents):
        # : Exclude masterAgent from the list of agents
        other_agents = [agent for agent in agents if agent is not masterAgent]

        # : Calculate the number of agents to update
        num_agents_to_update = int((param.Agent_Max-1) * param.Agent_Rate)  # : -1 은 primary 빼고 계산

        # : Get weights from the master agent
        master_weights = masterAgent.model.get_weights()

        # : Randomly select agents to update
        agents_to_update = random.sample(other_agents, num_agents_to_update)

        # : Generate random weights and normalize them so they sum to 1
        weights = np.random.random(len(agents_to_update))
        weights /= np.sum(weights)  # : Normalize the sum of weights to 1

        # : Update each selected agent's weights by mixing with master weights
        for agent, weight in zip(agents_to_update, weights):
            agent_weights = agent.model.get_weights()
            new_weights = []
            for master_weight, agent_weight in zip(master_weights, agent_weights):
                new_weight = master_weight * weight + agent_weight * (1 - weight)
                new_weights.append(new_weight)
            agent.model.set_weights(new_weights)
    # << : REM ==============================================================================

    def batch_train_epoch(self) :  
        self.batch_train_step()

    def getAction_Method(self):
        action = -9999  # : Initialize ...
        if randf(0, 1) <= self.epsilon:  # : Perform a random action with probability epsilon
            action = random.randrange(0, self.num_actions)
        else:  # : Perform the optimal action with probability (1 - epsilon)
            q = DQN_model(self.currentState).numpy()
            action = q.argmax()

        if self.epsilon > self.epsilonMinimumValue:
            self.epsilon = self.epsilon * 0.999
        return action
    
    
    # >> : REM ==================================================================
    def getAction_Method_REM(self):
        action = -9999  # : Initialize....
        q = self.get_combine_q_values()
        # : Choose the action with the highest average Q-value
        action = q.argmax()
        return action
    # << : REM ==================================================================
       
    def print2DState_Method(self) :
        if self.bShowGame is False :
            return 
        state_2D = self.currentState.reshape(self.gridSize, self.gridSize)

    def renderGame_Method(self, _frames, GameCount , CatchCount) :
        if self.bShowGame is False :
            return 
       
        self.screen.fill(WHITE) 
        stateInfo = self.env.getState()
        self.fruitPosition[0] = stateInfo[1]-1 
        self.fruitPosition[1] = stateInfo[0]-1
        self.basketPosition  = stateInfo[2]-1 
        pygame.draw.circle(self.screen, FRUIT_COLOR , 
            (self.fruitPosition[0] * self.cellSize + self.cellSize // 2 , 
            self.fruitPosition[1] * self.cellSize + self.cellSize // 2 ) ,
            self.fruitRadius)
        pygame.draw.rect(self.screen, self.basketColor , 
                (self.basketPosition * self.cellSize , 
                (self.gridSize -1) * self.cellSize , 
                self.cellSize , self.cellSize))
        EpochsText = self.font.render(f"Try: {GameCount+1}", True , TEXT_COLOR)
        catchCountText = self.font.render(f"Catch: {CatchCount}", True , TEXT_COLOR)
        self.screen.blit(EpochsText , (10, self.height - 20 )) 

        text_width , text_height = catchCountText.get_width() , catchCountText.get_height() 
        x = (self.width - text_width ) // 2 
        self.screen.blit(catchCountText , (x, 5))
        pygame.display.flip() 
        pygame.event.pump()
        self.clock.tick(_frames) 

    def getAction(self):
        action = 0
        if self.bRandomPlayer:  # : Random
            action = random.randint(0, 2)
        else:  # : Manual event-driven input
            for event in pygame.event.get():
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_LEFT and self.basketPosition > 0:
                        action = 1
                    elif event.key == pygame.K_RIGHT and self.basketPosition < self.gridSize - 1:
                        action = 2
            pygame.event.clear()
        return action

    def updateBasketPosition(self, action) : # : action - 0: stay, 1: move left, 2: move right
        if action == 1 and self.basketPosition > 0:
            self.basketPosition -= 1
        elif action == 2 and self.basketPosition < self.gridSize - 1:
            self.basketPosition += 1
        else :
            pass 
        
    def updateFruitPosition(self):
        self.fruitPosition[1] += 1   # : Increase fruit's vertical position by one
        if self.fruitPosition[1] >= self.gridSize - 1:  # : When reaching the bottom row (just before going out of bounds)
            if self.fruitPosition[0] == self.basketPosition:
                self.catchCount += 1  # : Increment the catch count
            else:
                self.lives -= 1       # : Decrement lives if the fruit isn’t caught
            self.fruitPosition = [random.randint(0, self.gridSize - 1), 0]  # : Reset fruit to a random column at the top

    def getState(self):
        state = np.zeros((self.gridSize, self.gridSize))
        state[self.fruitPosition[1], self.fruitPosition[0]] += 1  # : Mark fruit position with 1 at (y, x)
        state[self.gridSize - 1, self.basketPosition] += 2     # : Mark basket position with 2 at (bottom row, x)
        return state.reshape(1, self.gridSize, self.gridSize, 1)  # : Return in shape (batch_size, height, width, channel)

    def print2dState(self):
        state = self.getState()
        state_2D = state.reshape(self.gridSize, self.gridSize)  # : Reshape from (1, gridSize, gridSize, 1) to (gridSize, gridSize)

    # : Run the training loop
    def Play(self):
        print("============== Training Start ==============")
        self.initGame()
        self.winCount = self.catchCount = 0
        self.averageWinCount = 0
        self.continuousCount = 0
        for i in range(self.num_epochs + 1):
            self.err = 0
            self.env.reset()  # : Reset fruit and basket positions
            isGameOver = False
            self.currentState = self.env.observe()  # : Set state to the reset fruit and basket positions
            continueCount = self.winCount  # : Check consecutive win count

            self.current_step = i
            while not isGameOver:
                isGameOver, stateInfo = self.updateState_Method()
                self.print2DState_Method()
                self.renderGame_Method(self.frames, i, self.winCount)
                self.batch_train_step()

            graph.addLossHistory(self.err)
            graph.addWinRateHistory((float(self.winCount) / float(i + 1) * 100))

            # : Save every param.Average_Interval iterations
            if (i + 1) % param.Average_Interval == 0:
                graph.addAverageWinRateHistory(self.averageWinCount)
                self.averageWinCount = 0

                if (i + 1) % 1000 == 0:  # : Save every 1000 iterations
                    self.save_checkpoints_ing(i + 1)


            # >> : Check consecutive win count
            if continueCount < self.winCount:
                self.continuousCount += 1  
            else:
                self.continuousCount = 0
            msg = "Epoch: %6d, Error (err): %5.4f, Win count: %6d, Consecutive wins: %5d, Win ratio: %5.4f" % (
                i,
                self.err,
                self.winCount,
                self.continuousCount,
                float(self.winCount) / float(i + 1) * 100
            )
            util.SaveLog(msg, "data/result/Learning_Log.txt")
            # << :


        pygame.quit()

        graph.showHistory_catchgame() 
        graph.makeImage_catchgame()

        # >> : REM ======================================================== 
        self.save_checkpoints() 
        # << : REM ========================================================

        util.ShowLogIndention("<<<<   CatchGame::Play", -1, True)
        print("============== Training End ==============") 

    def autoPlay(self) :
        self.initGame() ; 
        self.bShowGame = True 
        while self.lives > 0:
            gameOver , _= self.updateState_Method_Auto()
            if gameOver :
                break; 
            self.renderGame(self.frames)

    def getAction_Method_Auto(self) : 
        action = -9999  
        self.currentState = self.env.observe() 
        q = DQN_model(self.currentState).numpy()
        action = q.argmax()
        return action
          
    def updateState_Method_Auto(self):
        action = self.getAction_Method_Auto()
        nextState, reward, gameOver, stateInfo = self.env.act(action)
        if (reward == 1):
            self.catchCount = self.winCount = self.winCount + 1
            self.averageWinCount += 1
            self.basketColor = CATCH_COLOR
        else:
            self.basketColor = BASKET_COLOR
        if (reward == -1):
            self.saved_states.append(nextState)  # : Save state when reward is -1
        return gameOver, reward  # stateInfo
          
    def Play_Auto(self):
        print("============== Validation Start ==============")
        self.frames = param.Frames
        self.winCount = self.catchCount = 0
        self.averageWinCount = 0
        for i in range(self.num_epochs + 1):
            self.err = 0
            self.env.reset()  # : Reset the game to the initial state
            isGameOver = False
            reward = 0
            while not isGameOver:
                isGameOver, reward = self.updateState_Method_Auto()
                self.renderGame_Method(self.frames, i, self.winCount)
                pygame.time.wait(10)
            graph.addWinRateHistory((float(self.winCount) / float(i + 1) * 100))
            if (i + 1) % param.Average_Interval == 0:
                graph.addAverageWinRateHistory(self.averageWinCount)
                self.averageWinCount = 0
            msg = "Epoch: %d, Win count: %d, Win ratio: %.4f" % (
                i,
                self.winCount,
                float(self.winCount) / float(i + 1) * 100
            )
            util.SaveLog(msg, "data/result/AutoPlay_Log.txt")
        graph.makeImage_catchgame_AutoPlay()
        util.ShowLog2D(self.saved_states, self.gridSize, True)
        pygame.quit()
        print("============== Validation End ==============")

if __name__ == "__main__":
    game = CatchGame(_auto=param.Auto)
    graph = gr.Graph()

    if game.auto:
        # : Measure validation time
        timer = util.ProgramTimer("data/result/AutoPlay_Time.txt")
        timer.start()

        game.Play_Auto()

        timer.end()  # : Print validation time
    else:
        # : Measure training time
        timer = util.ProgramTimer("data/result/Learning_Time.txt")
        timer.start()
        # : Training
        game.Play()
        # : Print training time
        timer.end()

    # : Add notification feature on Windows
    import sys

    if sys.platform == "win32":  # or os.name == "nt"
        import ctypes
        import winsound

        # : Play beeps in a continuous loop
        winsound.PlaySound(
            "SystemAsterisk",
            winsound.SND_ALIAS | winsound.SND_ASYNC | winsound.SND_LOOP
        )

        # : Show popup (blocks until user acknowledges)
        if game.auto:
            ctypes.windll.user32.MessageBoxW(
                None,
                "Validation Complete!",
                "Notification",
                0x40  # MB_ICONINFORMATION
            )
        else:
            ctypes.windll.user32.MessageBoxW(
                None,
                "Training Complete!",
                "Notification",
                0x40  # MB_ICONINFORMATION
            )

        # : Stop beeps
        winsound.PlaySound(None, winsound.SND_PURGE)
    else:
        # : Skip notification feature on non-Windows platforms
        print("Windows environment not detected. Skipping notification feature.")
