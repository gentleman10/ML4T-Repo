""""""  		  	   		 		  		  		  		    	 		 		   		 		  
"""  		  	   		 		  		  		  		    	 		 		   		 		  
Template for implementing QLearner  (c) 2015 Tucker Balch  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
Copyright 2018, Georgia Institute of Technology (Georgia Tech)  		  	   		 		  		  		  		    	 		 		   		 		  
Atlanta, Georgia 30332  		  	   		 		  		  		  		    	 		 		   		 		  
All Rights Reserved  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
Template code for CS 4646/7646  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
Georgia Tech asserts copyright ownership of this template and all derivative  		  	   		 		  		  		  		    	 		 		   		 		  
works, including solutions to the projects assigned in this course. Students  		  	   		 		  		  		  		    	 		 		   		 		  
and other users of this template code are advised not to share it with others  		  	   		 		  		  		  		    	 		 		   		 		  
or to make it available on publicly viewable websites including repositories  		  	   		 		  		  		  		    	 		 		   		 		  
such as github and gitlab.  This copyright statement should not be removed  		  	   		 		  		  		  		    	 		 		   		 		  
or edited.  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
We do grant permission to share solutions privately with non-students such  		  	   		 		  		  		  		    	 		 		   		 		  
as potential employers. However, sharing with other current or future  		  	   		 		  		  		  		    	 		 		   		 		  
students of CS 7646 is prohibited and subject to being investigated as a  		  	   		 		  		  		  		    	 		 		   		 		  
GT honor code violation.  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
-----do not edit anything above this line---  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
Student Name: Shashank Dwivedi 		  	   		 		  		  		  		    	 		 		   		 		  
GT User ID: sdwivedi63  		  	   		 		  		  		  		    	 		 		   		 		  
GT ID: 904311589   		  	   		 		  		  		  		    	 		 		   		 		  
"""  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
import random as rand  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
import numpy as np  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
class QLearner(object):
    def __init__(  		  	   		 		  		  		  		    	 		 		   		 		  
        self,  		  	   		 		  		  		  		    	 		 		   		 		  
        num_states=100,  		  	   		 		  		  		  		    	 		 		   		 		  
        num_actions=4,  		  	   		 		  		  		  		    	 		 		   		 		  
        alpha=0.2,  		  	   		 		  		  		  		    	 		 		   		 		  
        gamma=0.9,  		  	   		 		  		  		  		    	 		 		   		 		  
        rar=0.5,  		  	   		 		  		  		  		    	 		 		   		 		  
        radr=0.99,  		  	   		 		  		  		  		    	 		 		   		 		  
        dyna=0,  		  	   		 		  		  		  		    	 		 		   		 		  
        verbose=False,  		  	   		 		  		  		  		    	 		 		   		 		  
    ):
        self.verbose = verbose  		  	   		 		  		  		  		    	 		 		   		 		  
        self.num_actions = num_actions  		  	   		 		  		  		  		    	 		 		   		 		  
        self.s = 0  		  	   		 		  		  		  		    	 		 		   		 		  
        self.a = 0
        self.num_states = num_states
        self.alpha = alpha
        self.gamma = gamma
        self.rar = rar
        self.radr = radr
        self.dyna = dyna

        self.Q = np.zeros((num_states, num_actions))
        self.result_memory = {}
        self.s_a_visited = []


    def querysetstate(self, s):  		  	   		 		  		  		  		    	 		 		   		 		  
        """  		  	   		 		  		  		  		    	 		 		   		 		  
        Update the state without updating the Q-table  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
        :param s: The new state  		  	   		 		  		  		  		    	 		 		   		 		  
        :type s: int  		  	   		 		  		  		  		    	 		 		   		 		  
        :return: The selected action  		  	   		 		  		  		  		    	 		 		   		 		  
        :rtype: int  		  	   		 		  		  		  		    	 		 		   		 		  
        """  		  	   		 		  		  		  		    	 		 		   		 		  
        self.s = s
        if np.random.random() < self.rar:
            action = np.random.randint(0, self.num_actions)
        else:
            action = np.argmax(self.Q[s])
        self.a = action
        if self.verbose:
            print(f"s = {s}, a = {action}")
        return action  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
    def query(self, s_prime, r):
        max_q_prime = np.max(self.Q[s_prime])
        self.Q[self.s, self.a] = (1 - self.alpha) * self.Q[self.s, self.a] + \
                                 self.alpha * (r + self.gamma * max_q_prime)
        if self.dyna > 0:
            s_a_tuple = (self.s, self.a)
            if s_a_tuple not in self.result_memory:
                self.s_a_visited.append(s_a_tuple)
            self.result_memory[s_a_tuple] = (s_prime, r)

        if len(self.s_a_visited) > 0:
            indices_random = np.random.choice(len(self.s_a_visited), size=self.dyna)
            for idx in indices_random:
                s_random, a_random = self.s_a_visited[idx]
                s_prime_random, r_random = self.result_memory[(s_random, a_random)]

                max_q_random = np.max(self.Q[s_prime_random])
                self.Q[s_random, a_random] = (1 - self.alpha) * self.Q[s_random, a_random] + \
                                         self.alpha * (r_random + self.gamma * max_q_random)

        if np.random.random() < self.rar:
            action = np.random.randint(0, self.num_actions)
        else:
            action = np.argmax(self.Q[s_prime])

        self.rar *= self.radr
        self.s = s_prime
        self.a = action
        if self.verbose:
            print(f"s = {s_prime}, a = {action}, r={r}")  		  	   		 		  		  		  		    	 		 		   		 		  
        return action

    def author(self):
        return "sdwivedi63"

    def study_group(self):
        return "sdwivedi63"

    def gtid(self):
        return 904311589
  		  	   		 		  		  		  		    	 		 		   		 		  
  		  	   		 		  		  		  		    	 		 		   		 		  
if __name__ == "__main__":  		  	   		 		  		  		  		    	 		 		   		 		  
    print("Remember Q from Star Trek? Well, this isn't him")  		  	   		 		  		  		  		    	 		 		   		 		  
