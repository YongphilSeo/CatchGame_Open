'''
    Original for comparison
'''

import pygame
import random

import tensorflow as tf 
import numpy as np 
from keras.models import Sequential
from keras.layers import Dense , Flatten , Conv2D
from keras.optimizers import SGD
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

# : color 
WHITE = (255,255,255) 
FRUIT_COLOR = (255,0,0) 
BASKET_COLOR = (0,255,0)
CATCH_COLOR = (0,0,255)
TEXT_COLOR = (0,0,0)

gamma = param.Gamma 
maxMemory = param.Max_Memory 
actionCount = param.Action_Count     # 0: stay, 1: move left, 2: move right

# ====================================================================== #
#           ori_ code : parameters & utility function 
# ====================================================================== #
import math
import os

# : Define a utility function that returns a random float between s and e.
def randf(s, e):
    # util.ShowLogIndention("====   ::randf", 0, True)
    return (float(random.randrange(0, (e - s) * 9999)) / 10000) + s

# : Initialize neural network parameters with a truncated normal distribution.
def truncated_normal_intializer(stddev):
    # util.ShowLogIndention("====   ::truncated_normal_intializer", 0, True)
    return tf.keras.initializers.TruncatedNormal(mean=0.0, stddev=stddev, seed=None)

# : Define the Mean Squared Error (MSE) loss function.
def mse_loss(y_pred, y):  # : Takes predicted values y_pred and true values y as parameters.
    # util.ShowLogIndention("====   ::mse_loss", 0, True)
    return tf.reduce_sum(tf.square(y - y_pred)) / (2 * param.Batch_Size)

# ====================================================================== #
#           ori_ code : DQN 
# ====================================================================== #
# : Define the DQN model using tf.keras.Model
class DQN(tf.keras.Model):
    def __init__(self):
        # util.ShowLogIndention(">>>>   DQN::__init__", 1, True)
        super(DQN, self).__init__()
        # : 100 (current state - 10x10 grid) -> 128 -> 3
        self.hidden_layer_1 = tf.keras.layers.Dense(
            param.Hidden_Layer_Size,
            activation='relu',
            kernel_initializer=truncated_normal_intializer(1.0 / math.sqrt(float(param.Grid_Size * param.Grid_Size))),
            bias_initializer=truncated_normal_intializer(0.01)
        )
        self.hidden_layer_2 = tf.keras.layers.Dense(
            param.Hidden_Layer_Size,
            activation='relu',
            kernel_initializer=truncated_normal_intializer(1.0 / math.sqrt(float(param.Hidden_Layer_Size))),
            bias_initializer=truncated_normal_intializer(0.01)
        )
        self.output_layer = tf.keras.layers.Dense(
            param.Action_Count,
            activation=None,
            kernel_initializer=truncated_normal_intializer(1.0 / math.sqrt(float(param.Hidden_Layer_Size))),
            bias_initializer=truncated_normal_intializer(0.01)
        )

    def call(self, x):
        H1_output = self.hidden_layer_1(x)
        H2_output = self.hidden_layer_2(H1_output)
        output_layer = self.output_layer(H2_output)
        return tf.squeeze(output_layer)  # : Return Q-value

# ====================================================================== #
#           ori_ code : ReplayMemory 
# ====================================================================== #
# : Define the Replay Memory as a class.
class ReplayMemory:
    def __init__(self, gridSize, maxMemory, discount):
        self.maxMemory = maxMemory
        self.gridSize = gridSize
        self.state_size = self.gridSize * self.gridSize
        self.discount = discount
        self.inputState = np.empty((self.maxMemory, self.state_size), dtype=np.float32)
        self.actions = np.zeros(self.maxMemory, dtype=np.uint8)
        self.nextState = np.empty((self.maxMemory, self.state_size), dtype=np.float32)
        self.gameOver = np.empty(self.maxMemory, dtype=bool)
        self.rewards = np.empty(self.maxMemory, dtype=np.int8)
        self.count = 0
        self.current = 0

    # : Store an experience in the Replay Memory.
    def remember(self, currentState, action, reward, nextState, gameOver):
        self.actions[self.current] = action
        self.rewards[self.current] = reward
        self.inputState[self.current, ...] = currentState
        self.nextState[self.current, ...] = nextState
        self.gameOver[self.current] = gameOver
        self.count = max(self.count, self.current + 1)
        self.current = (self.current + 1) % self.maxMemory
        
    def getBatch(self, DQN_model, batch_size, num_actions, state_size):
        # : Select the maximum feasible batch size (early in training memory may be smaller than batch_size)
        memoryLength = self.count
        chosenBatchSize = min(batch_size, memoryLength)

        # : Initialize input and target arrays
        inputs = np.zeros((chosenBatchSize, state_size))
        targets = np.zeros((chosenBatchSize, num_actions))

        # : Populate values within the batch
        for i in range(chosenBatchSize):
            # : Randomly select an index
            randomIndex = random.randrange(0, memoryLength)

            # : Retrieve the current state and its Q-values
            current_inputState = np.reshape(self.inputState[randomIndex], (1, self.state_size))
            target = DQN_model(current_inputState).numpy()

            # : Retrieve the next state and compute the maximum Q-value for it
            current_nextState = np.reshape(self.nextState[randomIndex], (1, self.state_size))
            nextStateQ = DQN_model(current_nextState).numpy()
            nextStateMaxQ = np.amax(nextStateQ)

            # : If the game is over, update Q-value with the reward
            if self.gameOver[randomIndex]:
                target[self.actions[randomIndex]] = self.rewards[randomIndex]
            else:
                # : Otherwise, compute the target Q-value using the Bellman equation
                target[self.actions[randomIndex]] = self.rewards[randomIndex] + self.discount * nextStateMaxQ

            # : Assign values to input and target arrays
            inputs[i] = current_inputState
            targets[i] = target

        return inputs.astype('float32'), targets.astype('float32')

# ====================================================================== #
# : ori_code: Game Setup
# ====================================================================== #

# : Define the optimizer.
optimizer = tf.optimizers.SGD(param.Learning_Rate)
# : Instantiate the DQN model.
DQN_model = DQN()

# : Define the training function.
def train_step(model, x, y):
    with tf.GradientTape() as tape:
        y_pred = model(x)
        loss = mse_loss(y_pred, y)  # : Compute loss between predicted values y_pred and true values y

    gradients = tape.gradient(loss, model.trainable_variables)
    # util.ShowLog(gradients, True)
    # util.CheckEnterKey()
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

# ====================================================================== #
#           ori_code : Environment 
# ====================================================================== #
class CatchEnvironment():
    # : Initialize the environment's state parameters.
    def __init__(self, gridSize):
        self.gridSize = gridSize
        self.state_size = self.gridSize * self.gridSize
        self.state = np.empty(3, dtype=np.uint8)

    # : Return the observation result.
    def observe(self):
        canvas = self.drawState()
        canvas = np.reshape(canvas, (-1, self.state_size))
        return canvas.astype('float32')

    # : Render the current state (fruit, basket) on the canvas.
    def drawState(self):
        canvas = np.zeros((self.gridSize, self.gridSize))
        # : Draw the fruit on the canvas.
        canvas[self.state[0] - 1, self.state[1] - 1] += 1
        # : Draw the basket on the canvas.
        canvas[self.gridSize - 1, self.state[2] - 1] += 2  # : Verify whether the value becomes 3 upon reception.
        return canvas

    # : Reset the game to its initial state.
    def reset(self):
        initialFruitColumn = random.randrange(1, self.gridSize + 1)  # : Ensure the value ranges from 1 to gridSize.
        initialBucketPosition = random.randrange(1, self.gridSize + 1)
        # : Fruit starts at row 0; fruit column and basket column positions.
        self.state = np.array([0, initialFruitColumn, initialBucketPosition])
        return self.getState()
    
    # : Retrieve the current state.
    def getState(self):
        stateInfo = self.state  # : Information initialized by reset(): fruit row, fruit column, basket column
        fruit_row = stateInfo[0]  # : Fruit row position from initialized state
        fruit_col = stateInfo[1]  # : Fruit column position
        basket = stateInfo[2]     # : Basket column position
        return fruit_row, fruit_col, basket

    # : Provide reward for the agent's action.
    def getReward(self):
        fruitRow, fruitColumn, basket = self.getState()

        # : If the fruit has reached the bottom
        if fruitRow == self.gridSize - 1:
            # : Give a reward of 1 if the basket catches the fruit.
            if abs(fruitColumn - basket) == 0:
                return 1
            else:  # : Give a reward of -1 if the fruit is not caught.
                return -1
        else:  # : Return a reward of 0 for neutral state before the fruit hits the bottom.
            return 0

       
    # : Check if the game is over (game ends when the fruit reaches the bottom).
    def isGameOver(self):
        if self.state[0] == self.gridSize - 1:   # : Continue rendering until the basket and fruit positions match
            return True
        else:
            return False

    # : Update the basket position based on the action (move left, stay, move right).
    def updateState(self, action):
        move = 0
        if action == 0:
            move = -1
        elif action == 1:
            move = 0
        elif action == 2:
            move = 1
        fruitRow, fruitColumn, basket = self.getState()
        newBasket = min(max(1, basket + move), self.gridSize)  # : Clamp value between 1 and gridSize
        fruitRow = fruitRow + 1  # : The fruit falls one row down with each action
        self.state = np.array([fruitRow, fruitColumn, newBasket])

        
    # : Perform an action: 0 = move left, 1 = stay, 2 = move right
    def act(self, action):
        self.updateState(action)  # : Behaves differently from updateState_Method()
        reward = self.getReward()
        gameOver = self.isGameOver()
        return self.observe(), reward, gameOver, self.getState()


# ====================================================================== #
#           CatchGame 
# ====================================================================== #
class CatchGame :
    def __init__(self, _auto=False) :
        pygame.init()
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(None, 24)

        # : size
        self.width , self.height = param.Width , param.Height
        self.screen = pygame.display.set_mode((self.width, self.height))

        # : GRID
        self.gridSize = param.Grid_Size 
        self.cellSize = self.width // self.gridSize

        # : Maximum lives
        self.livesMax = param.Epochs  # param.DQN_Max_Learn
        # : fruit & basket positions
        self.fruitRadius = self.cellSize // 4
        self.fruitPosition = [random.randint(0, self.gridSize - 1), 0]  # : Fix y-coordinate at 0
        self.basketPosition = self.gridSize // 2  # : Fix x-coordinate only; y-coordinate fixed

        # : Random movement & rendering
        self.bRandomPlayer = False
        self.bShowGame = param.Show_Game
        self.frames = param.Frames 

        self.auto = _auto   # << : 

        # : Declare training configuration parameters
        self.epsilon             = param.Epsilon              # : Initial epsilon value for epsilon-greedy strategy
        self.epsilonMinimumValue = param.Epsilon_Min          # : Minimum epsilon value (will not decay below this)
        self.num_actions         = param.Action_Count         # : Number of actions available to the agent (left, stay, right)
        self.num_epochs          = param.Epochs               # : Number of training epochs
        self.hidden_size         = param.Hidden_Layer_Size    # : Number of nodes in the hidden layer
        self.maxMemory           = param.Max_Memory           # : Size of the replay memory
        self.batch_size          = param.Batch_Size           # : Batch size for training
        self.gridSize            = param.Grid_Size            # : Size of the game grid the agent plays on (10×10)
        self.state_size          = param.Grid_Size * param.Grid_Size  # : Game environment state size (gridSize × gridSize)
        self.discount            = param.Gamma                # : Discount factor γ
        self.learning_rate       = param.Learning_Rate        # : Learning rate
        self.basketColor = BASKET_COLOR 
        

        # >> :
        # : Declare tf.train.CheckpointManager for saving trained parameters
        # : Set up checkpoint managers for each agent
        self.ckpt_managers = self.setup_checkpoint_managers()
        
        if self.auto:
            self.ckpt = tf.train.Checkpoint(model=DQN_model)
            self.ckpt_manager = tf.train.CheckpointManager(
                self.ckpt,
                directory=os.getcwd() + "/data/result/",
                max_to_keep=5,
                checkpoint_name='model.ckpt'
            )
            self.loadModel()
            self.frames = param.Frames  # : Set speed to a level suitable for visual observation
        # << :

        self.saved_states = []      # << : Check Error State 

        self.initGame()
        
    # : Initialize game configuration values
    def initGame(self):
        # : Reset to initial values
        self.fruitPosition = [random.randint(0, self.gridSize - 1), 0]
        self.basketPosition = self.gridSize // 2
        self.lives = self.livesMax  # : Lives
        self.catchCount = 0         # : Score
        self.env = CatchEnvironment(self.gridSize)
        self.memory = ReplayMemory(self.gridSize, self.maxMemory, self.discount)
        self.winCount = 0
        self.averageWinCount = 0
        
        
    def loadModel(self):
        for manager in self.ckpt_managers:
            if manager.latest_checkpoint:  # : Check latest_checkpoint in each checkpoint manager
                self.ckpt.restore(manager.latest_checkpoint)
                return  # : Return after restoring one checkpoint
        
    def resetGame(self) :
        self.initGame() 
        
    def renderGame(self, _frames) :
        if self.bShowGame is False :
            return 
        self.screen.fill(WHITE) 
       # : fruit
        pygame.draw.circle(self.screen, FRUIT_COLOR , 
            (self.fruitPosition[0] * self.cellSize + self.cellSize // 2 , 
            self.fruitPosition[1] * self.cellSize + self.cellSize // 2 ) ,
            self.fruitRadius)
        # : basket 
        pygame.draw.rect(self.screen, BASKET_COLOR , 
                (self.basketPosition * self.cellSize , 
                (self.gridSize -1) * self.cellSize , 
                self.cellSize , self.cellSize))
        # : lives , catchCount
        livesText = self.font.render(f"Lives: {self.lives}", True , TEXT_COLOR)
        catchCountText = self.font.render(f"Catch: {self.catchCount}", True , TEXT_COLOR)
        self.screen.blit(livesText , (10, self.height - 20 )) 

        text_width , text_height = catchCountText.get_width() , catchCountText.get_height() 
        x = (self.width - text_width ) // 2 
        self.screen.blit(catchCountText , (x, 5))

        pygame.display.flip() 
        pygame.event.pump()
        self.clock.tick(_frames) 

    def updateState(self):  # : Random or human player for play testing
        action = self.getAction()
        self.updateBasketPosition(action)
        self.updateFruitPosition()

    # >> : ori_code
    # : Function to update the state
    def updateState_Method(self):
        action = self.getAction_Method()  # : Determine action based on current state using learned policy or exploration strategy
        # : Agent performs the action and receives reward and next state information
        nextState, reward, gameOver, stateInfo = self.env.act(action)  # : stateInfo is unused

        # : If the fruit was successfully caught, increment the win count
        if reward == 1:
            self.catchCount = self.winCount = self.winCount + 1
            self.averageWinCount += 1
            self.basketColor = CATCH_COLOR
        else:
            self.basketColor = BASKET_COLOR

        # : Store the agent’s experience in Replay Memory
        # : Save important training data (current state, action, reward, next state, game over flag) to memory (experience replay)
        self.memory.remember(self.currentState, action, reward, nextState, gameOver)
        self.currentState = nextState
        return gameOver , stateInfo 

    def batch_train_step(self):  # : Perform batch-size training per step using replay memory
        # : Fetch batch data from Replay Memory for training.
        inputs, targets = self.memory.getBatch(DQN_model, self.batch_size, self.num_actions, self.state_size)
        # : Execute optimization and compute the loss.
        _, loss_print = train_step(DQN_model, inputs, targets), mse_loss(DQN_model(inputs), targets)
        graph.addStepLossHistory(loss_print)  # : Store loss history for each step
        self.err = self.err + loss_print  # : Add the computed loss to current error to track total epoch loss

    # : Same functionality as batch_train_step, renamed for distinction
    def batch_train_epoch(self):  # : Perform batch-size training per epoch using replay memory
        self.batch_train_step()

    def getAction_Method(self):
        action = -9999  # : Initialize action variable
        if randf(0, 1) <= self.epsilon:  # : Take a random action with probability epsilon
            action = random.randrange(0, self.num_actions)
        else:
            q = DQN_model(self.currentState).numpy()
            action = q.argmax()

        if self.epsilon > self.epsilonMinimumValue:
            self.epsilon = self.epsilon * 0.999
        return action
    

    def print2DState_Method(self) :
        if self.bShowGame is False :
            return 
        state_2D = self.currentState.reshape(self.gridSize, self.gridSize)
        util.ShowLog(state_2D)    
        
    def renderGame_Method(self, _frames, GameCount , CatchCount) :
        if self.bShowGame is False :
            return 
        
        self.screen.fill(WHITE) 

        # >> : Re-map position values (column to x, row to y)
        stateInfo = self.env.getState()
        self.fruitPosition[0] = stateInfo[1] - 1
        self.fruitPosition[1] = stateInfo[0] - 1
        self.basketPosition = stateInfo[2] - 1
        # << : ori_

        # : fruit
        pygame.draw.circle(self.screen, FRUIT_COLOR , 
            (self.fruitPosition[0] * self.cellSize + self.cellSize // 2 , 
            self.fruitPosition[1] * self.cellSize + self.cellSize // 2 ) ,
            self.fruitRadius)
        # : basket 
        pygame.draw.rect(self.screen, self.basketColor , 
                (self.basketPosition * self.cellSize , 
                (self.gridSize -1) * self.cellSize , 
                self.cellSize , self.cellSize))
        
        # : Epochs , catchCount
        EpochsText = self.font.render(f"Try: {GameCount}", True , TEXT_COLOR)
        catchCountText = self.font.render(f"Catch: {CatchCount}", True , TEXT_COLOR)
        self.screen.blit(EpochsText , (10, self.height - 20 )) 

        text_width , text_height = catchCountText.get_width() , catchCountText.get_height() 
        x = (self.width - text_width ) // 2 
        self.screen.blit(catchCountText , (x, 5))

        # : 
        pygame.display.flip() 
        pygame.event.pump()

        self.clock.tick(_frames) 
        
    def getAction(self):
        action = 0
        
        if self.bRandomPlayer:  # : Random
            action = random.randint(0, 2)
        else:  # : Manual event handling
            for event in pygame.event.get():
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_LEFT and self.basketPosition > 0:
                        action = 1
                    elif event.key == pygame.K_RIGHT and self.basketPosition < self.gridSize - 1:
                        action = 2
            pygame.event.clear()
        return action

    def updateBasketPosition(self, action):  # : Update basket position based on action: 0 = stay, 1 = move left, 2 = move right
        if action == 1 and self.basketPosition > 0:
            self.basketPosition -= 1
            util.ShowLog(f"Basket Position : {self.basketPosition}  <<< Left!")
        elif action == 2 and self.basketPosition < self.gridSize - 1:
            self.basketPosition += 1
            util.ShowLog(f"Basket Position : {self.basketPosition}  >>> Right!")
        else:
            util.ShowLog(f"Basket Position : {self.basketPosition}  --- Stay!")

    def updateFruitPosition(self):
        # : Fruit position update
        self.fruitPosition[1] += 1   # : Increment vertical position
        if self.fruitPosition[1] >= self.gridSize - 1:  # : At bottom row, just before going out of bounds
            if self.fruitPosition[0] == self.basketPosition:
                self.catchCount += 1  # : Increment catch count
                util.ShowLog(f"{self.lives} : {self.catchCount} >-< Catch!")
            else:
                self.lives -= 1
                util.ShowLog(f"{self.lives} : {self.catchCount} ___ Missed!")

            # : Reposition
            self.fruitPosition = [random.randint(0, self.gridSize - 1), 0]  # : Reset to the top
        

    def getState(self):
        state = np.zeros((self.gridSize, self.gridSize))
        state[self.fruitPosition[1], self.fruitPosition[0]] += 1  # : Mark ball position with 1 at (y, x)
        state[self.gridSize - 1, self.basketPosition] += 2       # : Mark basket position with 2 at (bottom row, x)
        return state.reshape(1, self.gridSize, self.gridSize, 1)  # : Return shape (batch_size, height, width, channel)

    def print2dState(self):
        state = self.getState()
        state_2D = state.reshape(self.gridSize, self.gridSize)  # : Reshape from (1, gridSize, gridSize, 1) to (gridSize, gridSize)
        #print(state_2D)

    # : Run training loop
    def Play(self):
        print("============== Training Start ==============")

        self.initGame()
        self.winCount = self.catchCount = 0
        self.averageWinCount = 0
        self.continuousCount = 0

        for i in range(self.num_epochs + 1):
            self.err = 0
            self.env.reset()                     # : Reset fruit and basket positions
            isGameOver = False
            self.currentState = self.env.observe()  # : Set state to the reset fruit and basket positions
            continueCount = self.winCount       # : Check consecutive win count

            # >> : Check game-over condition
            while not isGameOver:
                isGameOver, stateInfo = self.updateState_Method()
                self.print2DState_Method()
                self.renderGame_Method(self.frames, i, self.winCount)
                self.batch_train_step()

            graph.addLossHistory(self.err)
            graph.addWinRateHistory((float(self.winCount) / float(i + 1) * 100))

            if (i + 1) % param.Average_Interval == 0:
                graph.addAverageWinRateHistory(self.averageWinCount)  # : Save average win rate at intervals
                self.averageWinCount = 0

                if (i + 1) % 1000 == 0:  # : Save every 1000 iterations
                    self.save_checkpoints_ing(i + 1)
            # << : End game-over check

            # >> : Check consecutive win count
            if continueCount < self.winCount:
                self.continuousCount += 1
            else:
                self.continuousCount = 0
            msg = "Epoch: %6d, Error(err): %5.4f, Win count: %6d, Consecutive win count: %5d, Win ratio: %5.4f" % (
                i, self.err, self.winCount, self.continuousCount, float(self.winCount) / float(i + 1) * 100
            )
            util.SaveLog(msg, "data/result/Learning_Log.txt")
        pygame.quit()

        graph.showHistory_catchgame()
        graph.makeImage_catchgame()

        self.save_checkpoints()
        util.ShowLogIndention("<<<<   CatchGame::Play", -1, True)
        print("============== Training End ==============")

    
    # : Not used anymore… replaced by Play_Auto()
    def autoPlay(self):
        self.initGame()
        self.bShowGame = True
        while self.lives > 0:
            gameOver, _ = self.updateState_Method_Auto()
            if gameOver:
                break
            self.renderGame(self.frames)

    # : Create checkpoint manager
    def setup_checkpoint_managers(self):
        managers = []
        checkpoint = tf.train.Checkpoint(model=DQN_model)
        manager = tf.train.CheckpointManager(
            checkpoint,
            directory=os.getcwd() + f"/data/result/agent_{1}",
            max_to_keep=param.Epochs,
            checkpoint_name='model.ckpt'
        )
        managers.append(manager)
        return managers

        
    # : Save checkpoints.
    def save_checkpoints(self):
        for idx, manager in enumerate(self.ckpt_managers):
            save_path = manager.save(checkpoint_number=idx+1)
            print(f"The {idx+1}th parameter has been saved to the {save_path} path.")

    # : Save intermediate checkpoints.
    def save_checkpoints_ing(self, loopCount: int):
        for idx, manager in enumerate(self.ckpt_managers):
            save_path = manager.save(checkpoint_number=loopCount)
            print(f"The {loopCount}th parameter of the {idx+1}th agent has been saved to the {save_path} path.")

    def getAction_Method_Auto(self):
        action = -9999  # : Initialize Q-value
        self.currentState = self.env.observe()
        q = DQN_model(self.currentState).numpy()
        # : Select the action with the highest Q(s, a)
        action = q.argmax()
        return action

    def updateState_Method_Auto(self):
        action = self.getAction_Method_Auto()
        nextState, reward, gameOver, stateInfo = self.env.act(action)

        # : If the fruit was caught, increment the win count
        if reward == 1:
            self.catchCount = self.winCount = self.winCount + 1
            self.averageWinCount += 1
            self.basketColor = CATCH_COLOR
        else:
            self.basketColor = BASKET_COLOR

        # >> : Error validation
        if reward == -1:
            self.saved_states.append(nextState)  # : Save state when reward is -1
        # << :
        return gameOver, reward  # : Return game over flag and reward

    def Play_Auto(self):
        # # util.ShowLogIndention(">>>>   CatchGame::Play_Auto", 1, True)
        print("============== Validation Start ==============")
        util.ShowLog("============== Validation Start ==============")
        self.frames = param.Frames
        self.winCount = self.catchCount = 0
        self.averageWinCount = 0 
        for i in range(self.num_epochs + 1):
            self.err = 0 
            self.env.reset()    # : Reset fruit and basket positions
            # self.resetGame()  # Reset the game to the initial state
            isGameOver = False
            reward = 0
            while not isGameOver:
                isGameOver, reward = self.updateState_Method_Auto() 
                self.renderGame_Method(self.frames, i, self.winCount)
                pygame.time.wait(10)

            # : During auto play, only record win rate
            # graph.addLossHistory(self.err)
            graph.addWinRateHistory((float(self.winCount) / float(i + 1) * 100))
            if (i + 1) % param.Average_Interval == 0:
                graph.addAverageWinRateHistory(self.averageWinCount)
                self.averageWinCount = 0
            # :
            msg = "Epoch: %d, Win count: %d, Win ratio: %.4f" % (
                i,
                self.winCount,
                float(self.winCount) / float(i + 1) * 100
            )
            util.ShowLog(msg, True)
            util.SaveLog(msg, "data/result/AutoPlay_Log.txt")

        print("Game Over. Your auto-play score: {}".format(self.catchCount))

        # : During auto-play, only display win rate
        graph.makeImage_catchgame_AutoPlay()

        # >> : Error validation
        util.ShowLog2D(self.saved_states, self.gridSize, True)
        print("Total Error Count : {}".format(len(self.saved_states)))
        # << :

        pygame.quit()
        util.ShowLog("============== Validation End ==============")
        print("============== Validation End ==============")

if __name__ == "__main__":
    game = CatchGame(_auto=param.Auto)
    graph = gr.Graph()

    if game.auto:
        # : Measure validation time
        timer = util.ProgramTimer("data/result/AutoPlay_Time.txt")
        timer.start()
        game.Play_Auto()  # : Validation
        timer.end()  # : Print validation time

    else:
        # : Measure training time
        timer = util.ProgramTimer("data/result/Learning_Time.txt")
        timer.start()
        # : Training
        game.Play()
        # : Print training time
        timer.end()

    # : Add notification feature for Windows
    import sys

    if sys.platform == "win32":  # or os.name == "nt"
        import ctypes
        import winsound

        # : Play beep in an infinite loop
        winsound.PlaySound(
            "SystemAsterisk",
            winsound.SND_ALIAS | winsound.SND_ASYNC | winsound.SND_LOOP
        )

        # : Show popup (blocks until acknowledged)
        if game.auto:
            ctypes.windll.user32.MessageBoxW(
                None,
                "Validation complete!",
                "Notification",
                0x40  # MB_ICONINFORMATION
            )
        else:
            ctypes.windll.user32.MessageBoxW(
                None,
                "Training complete!",
                "Notification",
                0x40  # MB_ICONINFORMATION
            )

        # : Stop beep
        winsound.PlaySound(None, winsound.SND_PURGE)

    else:
        # : Skip notification feature on non-Windows platforms
        print("Non-Windows environment detected. Skipping notification feature.")
