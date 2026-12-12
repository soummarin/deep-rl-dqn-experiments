# Extracted Notebook Execution Summaries

Verbatim execution outputs captured from the original executed notebooks.


## `notebooks/exercise_1/EX1_Ablation_CartPole.ipynb`

### Cell 27
```text
DQN hard (reference)   seed 0 | train score   306.6 | 52409 env steps | 52346 gradient steps | 92 s elapsed
DQN hard (reference)   seed 1 | train score   278.1 | 49866 env steps | 49803 gradient steps | 178 s elapsed
DQN hard (reference)   seed 2 | train score   226.4 | 46456 env steps | 46393 gradient steps | 257 s elapsed
DQN soft               seed 0 | train score   336.5 | 52725 env steps | 52662 gradient steps | 356 s elapsed
DQN soft               seed 1 | train score   373.4 | 57081 env steps | 57018 gradient steps | 462 s elapsed
DQN soft               seed 2 | train score   413.2 | 63710 env steps | 63647 gradient steps | 583 s elapsed
No replay              seed 0 | train score   229.1 | 43258 env steps | 43195 gradient steps | 650 s elapsed
No replay              seed 1 | train score   312.7 | 51189 env steps | 51126 gradient steps | 731 s elapsed
No replay              seed 2 | train score   304.8 | 60209 env steps | 60146 gradient steps | 825 s elapsed
No target network      seed 0 | train score   296.3 | 54341 env steps | 54278 gradient steps | 917 s elapsed
No target network      seed 1 | train score   334.3 | 56002 env steps | 55939 gradient steps | 1012 s elapsed
No target network      seed 2 | train score   337.0 | 63621 env steps | 63558 gradient steps | 1123 s elapsed
```

### Cell 31
```text
seed 0  seed 1  seed 2   mean    min    max
variant                                                          
DQN hard (reference)   306.6   278.1   226.4  270.4  226.4  306.6
DQN soft               336.5   373.4   413.2  374.4  336.5  413.2
No replay              229.1   312.7   304.8  282.2  229.1  312.7
No target network      296.3   334.3   337.0  322.5  296.3  337.0
```

### Cell 36
```text
DQN hard (reference)   seed 0 | greedy   271.6 ±   41.4 | min 179, max 343
DQN hard (reference)   seed 1 | greedy   500.0 ±    0.0 | min 500, max 500
DQN hard (reference)   seed 2 | greedy   155.8 ±   20.4 | min 130, max 197
DQN soft               seed 0 | greedy   500.0 ±    0.0 | min 500, max 500
DQN soft               seed 1 | greedy   500.0 ±    0.0 | min 500, max 500
DQN soft               seed 2 | greedy   468.9 ±   93.4 | min 168, max 500
No replay              seed 0 | greedy   340.3 ±   40.2 | min 284, max 440
No replay              seed 1 | greedy   485.2 ±   14.3 | min 458, max 500
No replay              seed 2 | greedy   357.8 ±   59.9 | min 256, max 485
No target network      seed 0 | greedy   198.9 ±   10.8 | min 182, max 218
No target network      seed 1 | greedy   235.0 ±   14.4 | min 209, max 259
No target network      seed 2 | greedy   500.0 ±    0.0 | min 500, max 500
```

### Cell 38
```text
train mean  train min  train max  greedy mean  \
variant                                                               
DQN hard (reference)       270.4      226.4      306.6        309.2   
DQN soft                   374.4      336.5      413.2        489.6   
No replay                  282.2      229.1      312.7        394.4   
No target network          322.5      296.3      337.0        311.3   
                      greedy min  greedy max  Δ greedy vs ref  \
variant                                                         
DQN hard (reference)       155.8       500.0              0.0   
DQN soft                   469.0       500.0            180.5   
No replay                  340.3       485.2             85.3   
No target network          199.0       500.0              2.2   
                     > band ? (train) > band ? (greedy)  
variant                                                  
DQN hard (reference)                -                 -  
DQN soft                          yes                no  
No replay                          no                no  
No target network                  no                no
```

### Cell 39
```text
seed 0  seed 1  seed 2
DQN hard (reference)   271.6   500.0   155.8
DQN soft               500.0   500.0   469.0
No replay              340.3   485.2   357.8
No target network      199.0   235.0   500.0
```

### Cell 40
```text
DQN hard (reference)   -> best seed 1 -> dqn_cartpole_hard_best.pth
DQN soft               -> best seed 0 -> dqn_cartpole_soft_best.pth
No replay              -> best seed 1 -> dqn_cartpole_noreplay_best.pth
No target network      -> best seed 2 -> dqn_cartpole_notarget_best.pth
```


## `notebooks/exercise_1/EX1_Ablation_LunarLander.ipynb`

### Cell 29
```text
DQN hard (reference)   seed 0 | train score   231.9 | 458103 env steps | 114510 gradient steps | 394 s elapsed
DQN hard (reference)   seed 1 | train score   228.5 | 425771 env steps | 106427 gradient steps | 762 s elapsed
DQN hard (reference)   seed 2 | train score   240.3 | 371879 env steps | 92954 gradient steps | 1084 s elapsed
DQN soft               seed 0 | train score   234.7 | 460636 env steps | 115144 gradient steps | 1509 s elapsed
DQN soft               seed 1 | train score   190.8 | 487121 env steps | 121765 gradient steps | 1958 s elapsed
DQN soft               seed 2 | train score   247.6 | 328657 env steps | 82149 gradient steps | 2260 s elapsed
No replay              seed 0 | train score   -63.4 | 451109 env steps | 112762 gradient steps | 2614 s elapsed
No replay              seed 1 | train score  -104.3 | 415771 env steps | 103927 gradient steps | 2941 s elapsed
No replay              seed 2 | train score  -168.4 | 338216 env steps | 84539 gradient steps | 3207 s elapsed
No target network      seed 0 | train score   252.7 | 378199 env steps | 94534 gradient steps | 3532 s elapsed
No target network      seed 1 | train score   233.1 | 497461 env steps | 124350 gradient steps | 3958 s elapsed
No target network      seed 2 | train score   228.7 | 385304 env steps | 96311 gradient steps | 4286 s elapsed
```

### Cell 33
```text
seed 0  seed 1  seed 2   mean    min    max
variant                                                          
DQN hard (reference)   231.9   228.5   240.3  233.6  228.5  240.3
DQN soft               234.7   190.8   247.6  224.3  190.8  247.6
No replay              -63.4  -104.3  -168.4 -112.0 -168.4  -63.4
No target network      252.7   233.1   228.7  238.2  228.7  252.7
```

### Cell 38
```text
DQN hard (reference)   seed 0 | greedy   234.5 ±   41.8 | min 128, max 294
DQN hard (reference)   seed 1 | greedy   196.1 ±  108.3 | min -118, max 284
DQN hard (reference)   seed 2 | greedy   247.8 ±   28.6 | min 148, max 283
DQN soft               seed 0 | greedy   225.7 ±   48.9 | min 111, max 284
DQN soft               seed 1 | greedy   189.1 ±   61.9 | min -9, max 268
DQN soft               seed 2 | greedy   184.2 ±   99.3 | min -47, max 292
No replay              seed 0 | greedy   -15.4 ±   20.8 | min -61, max 16
No replay              seed 1 | greedy   -68.0 ±   29.5 | min -118, max -9
No replay              seed 2 | greedy  -107.3 ±   19.6 | min -159, max -74
No target network      seed 0 | greedy   203.8 ±   56.4 | min 30, max 283
No target network      seed 1 | greedy   183.9 ±  125.2 | min -123, max 286
No target network      seed 2 | greedy   227.1 ±   47.0 | min 127, max 275
```

### Cell 40
```text
train mean  train min  train max  greedy mean  \
variant                                                               
DQN hard (reference)       233.6      228.5      240.3        226.1   
DQN soft                   224.3      190.8      247.6        199.7   
No replay                 -112.0     -168.4      -63.4        -63.5   
No target network          238.2      228.7      252.7        204.9   
                      greedy min  greedy max  Δ greedy vs ref  \
variant                                                         
DQN hard (reference)       196.1       247.8              0.0   
DQN soft                   184.2       225.7            -26.5   
No replay                 -107.3       -15.4           -289.7   
No target network          183.9       227.1            -21.2   
                     > band ? (train) > band ? (greedy)  
variant                                                  
DQN hard (reference)                -                 -  
DQN soft                           no                no  
No replay                         yes               yes  
No target network                  no                no
```

### Cell 41
```text
seed 0  seed 1  seed 2
DQN hard (reference)   234.5   196.1   247.8
DQN soft               225.7   189.1   184.2
No replay              -15.4   -68.0  -107.3
No target network      203.8   183.9   227.1
```

### Cell 42
```text
DQN hard (reference)   -> best seed 2 -> dqn_lunarlander_hard_best.pth
DQN soft               -> best seed 0 -> dqn_lunarlander_soft_best.pth
No replay              -> best seed 0 -> dqn_lunarlander_noreplay_best.pth
No target network      -> best seed 2 -> dqn_lunarlander_notarget_best.pth
```


## `notebooks/exercise_1/EX1_Ablation_Pong.ipynb`

### Cell 10
```text
A.L.E: Arcade Learning Environment (version 0.12.1+8a8fafb)
[Powered by Stella]
observation space : Box(0, 255, (4, 84, 84), uint8)
action space      : Discrete(6)
state             : (4, 84, 84) uint8 | min 52 max 236
```

### Cell 11
```text
random agent: one game = 977 agent steps, return -21
```

### Cell 29
```text
DQN hard (reference)   seed 0 | train score  -20.9 | 337 games | 290001 gradient steps | 1715 s elapsed
DQN hard (reference)   seed 1 | train score  -13.1 | 215 games | 290001 gradient steps | 3413 s elapsed
DQN hard (reference)   seed 2 | train score  -21.0 | 341 games | 290001 gradient steps | 5138 s elapsed
DQN soft               seed 0 | train score   -9.8 | 198 games | 290001 gradient steps | 6940 s elapsed
DQN soft               seed 1 | train score   -5.9 | 198 games | 290001 gradient steps | 8734 s elapsed
DQN soft               seed 2 | train score  -10.8 | 198 games | 290001 gradient steps | 10527 s elapsed
No replay              seed 0 | train score  -21.0 | 344 games | 290001 gradient steps | 12203 s elapsed
No replay              seed 1 | train score  -20.9 | 342 games | 290001 gradient steps | 13873 s elapsed
No replay              seed 2 | train score  -21.0 | 343 games | 290001 gradient steps | 15552 s elapsed
No target network      seed 0 | train score  -11.2 | 217 games | 290001 gradient steps | 17277 s elapsed
No target network      seed 1 | train score  -20.9 | 343 games | 290001 gradient steps | 19024 s elapsed
No target network      seed 2 | train score  -12.6 | 217 games | 290001 gradient steps | 20756 s elapsed
```

### Cell 33
```text
seed 0  seed 1  seed 2  mean   min   max
variant                                                       
DQN hard (reference)   -20.9   -13.1   -21.0 -18.3 -21.0 -13.1
DQN soft                -9.8    -5.9   -10.8  -8.8 -10.8  -5.9
No replay              -21.0   -20.9   -21.0 -21.0 -21.0 -20.9
No target network      -11.2   -20.9   -12.6 -14.9 -20.9 -11.2
```

### Cell 38
```text
DQN hard (reference)   seed 0 | greedy   -21.0 ±    0.0 | min -21, max -21
DQN hard (reference)   seed 1 | greedy   -13.1 ±    4.3 | min -16, max -2
DQN hard (reference)   seed 2 | greedy   -21.0 ±    0.0 | min -21, max -21
DQN soft               seed 0 | greedy    -1.9 ±    9.4 | min -13, max 15
DQN soft               seed 1 | greedy     1.4 ±    2.9 | min -2, max 5
DQN soft               seed 2 | greedy   -11.7 ±    4.0 | min -17, max -7
No replay              seed 0 | greedy   -21.0 ±    0.0 | min -21, max -21
No replay              seed 1 | greedy   -21.0 ±    0.0 | min -21, max -21
No replay              seed 2 | greedy   -21.0 ±    0.0 | min -21, max -21
No target network      seed 0 | greedy    -9.7 ±    4.6 | min -16, max -1
No target network      seed 1 | greedy   -21.0 ±    0.0 | min -21, max -21
No target network      seed 2 | greedy    -8.7 ±    5.0 | min -14, max -2
```

### Cell 40
```text
train mean  train min  train max  greedy mean  \
variant                                                               
DQN hard (reference)       -18.3      -21.0      -13.1        -18.3   
DQN soft                    -8.8      -10.8       -5.9         -4.1   
No replay                  -21.0      -21.0      -20.9        -21.0   
No target network          -14.9      -20.9      -11.2        -13.1   
                      greedy min  greedy max  Δ greedy vs ref  \
variant                                                         
DQN hard (reference)       -21.0       -13.0              0.0   
DQN soft                   -11.7         1.4             14.2   
No replay                  -21.0       -21.0             -2.7   
No target network          -21.0        -8.6              5.2   
                     > band ? (train) > band ? (greedy)  
variant                                                  
DQN hard (reference)                -                 -  
DQN soft                          yes               yes  
No replay                          no                no  
No target network                  no                no
```

### Cell 41
```text
seed 0  seed 1  seed 2
DQN hard (reference)   -21.0   -13.0   -21.0
DQN soft                -2.0     1.4   -11.7
No replay              -21.0   -21.0   -21.0
No target network       -9.7   -21.0    -8.6
```

### Cell 42
```text
DQN hard (reference)   -> best seed 1 -> dqn_pong_hard_best.pth
DQN soft               -> best seed 1 -> dqn_pong_soft_best.pth
No replay              -> best seed 0 -> dqn_pong_noreplay_best.pth
No target network      -> best seed 2 -> dqn_pong_notarget_best.pth
```


## `notebooks/exercise_2/EX2_DDQN_Dueling_CartPole.ipynb`

### Cell 26
```text
Exercise 1 files found in: /kaggle/input/notebooks/kamifiza/ex1-ablation-cartplot
DQN                    seed 0 | reused from Exercise 1
DQN                    seed 1 | reused from Exercise 1
DQN                    seed 2 | reused from Exercise 1
DQN                    seed 0 | already done, skipped
DQN                    seed 1 | already done, skipped
DQN                    seed 2 | already done, skipped
Double DQN             seed 0 | train score   320.3 | 54476 env steps | 54413 gradient steps | 118 s elapsed
Double DQN             seed 1 | train score   303.4 | 53507 env steps | 53444 gradient steps | 236 s elapsed
Double DQN             seed 2 | train score   222.3 | 42202 env steps | 42139 gradient steps | 330 s elapsed
Dueling DQN            seed 0 | train score   344.9 | 55918 env steps | 55855 gradient steps | 501 s elapsed
Dueling DQN            seed 1 | train score   308.4 | 50543 env steps | 50480 gradient steps | 661 s elapsed
Dueling DQN            seed 2 | train score   231.9 | 46664 env steps | 46601 gradient steps | 810 s elapsed
Dueling Double DQN     seed 0 | train score   355.5 | 52455 env steps | 52392 gradient steps | 979 s elapsed
Dueling Double DQN     seed 1 | train score   234.8 | 40614 env steps | 40551 gradient steps | 1107 s elapsed
Dueling Double DQN     seed 2 | train score   355.2 | 61114 env steps | 61051 gradient steps | 1302 s elapsed
```

### Cell 30
```text
seed 0  seed 1  seed 2   mean    min    max
variant                                                        
DQN                  306.6   278.1   226.4  270.4  226.4  306.6
Double DQN           320.3   303.4   222.3  282.0  222.3  320.3
Dueling DQN          344.9   308.4   231.9  295.1  231.9  344.9
Dueling Double DQN   355.5   234.8   355.2  315.2  234.8  355.5
```

### Cell 36
```text
DQN                    seed 0 | greedy   271.6 ±   41.4 | mean Q   85.59 | mean G   66.15 | bias  +19.44
DQN                    seed 1 | greedy   500.0 ±    0.0 | mean Q  130.96 | mean G   98.87 | bias  +32.08
DQN                    seed 2 | greedy   155.8 ±   20.4 | mean Q   85.25 | mean G   50.00 | bias  +35.24
Double DQN             seed 0 | greedy   199.2 ±  102.8 | mean Q  118.21 | mean G   54.77 | bias  +63.45
Double DQN             seed 1 | greedy   500.0 ±    0.0 | mean Q  135.24 | mean G   98.87 | bias  +36.37
Double DQN             seed 2 | greedy   171.3 ±    3.9 | mean Q  132.04 | mean G   52.55 | bias  +79.49
Dueling DQN            seed 0 | greedy   500.0 ±    0.0 | mean Q  135.17 | mean G   98.87 | bias  +36.29
Dueling DQN            seed 1 | greedy   500.0 ±    0.0 | mean Q  120.87 | mean G   98.87 | bias  +22.00
Dueling DQN            seed 2 | greedy   500.0 ±    0.0 | mean Q  122.80 | mean G   98.87 | bias  +23.93
Dueling Double DQN     seed 0 | greedy   500.0 ±    0.0 | mean Q  106.54 | mean G   98.87 | bias   +7.67
Dueling Double DQN     seed 1 | greedy   172.7 ±    8.8 | mean Q   68.70 | mean G   52.81 | bias  +15.89
Dueling Double DQN     seed 2 | greedy   435.8 ±   47.2 | mean Q   92.18 | mean G   78.17 | bias  +14.01
```

### Cell 38
```text
train mean  train min  train max  greedy mean  greedy min  \
variant                                                                         
DQN                      270.4      226.4      306.6        309.2       155.8   
Double DQN               282.0      222.3      320.3        290.2       171.3   
Dueling DQN              295.1      231.9      344.9        500.0       500.0   
Dueling Double DQN       315.2      234.8      355.5        369.5       172.6   
                    greedy max  Δ greedy vs ref > band ? (train)  \
variant                                                            
DQN                      500.0              0.0                -   
Double DQN               500.0            -19.0               no   
Dueling DQN              500.0            190.8               no   
Dueling Double DQN       500.0             60.3               no   
                   > band ? (greedy)  
variant                               
DQN                                -  
Double DQN                        no  
Dueling DQN                       no  
Dueling Double DQN                no
```

### Cell 39
```text
seed 0  seed 1  seed 2
DQN                  271.6   500.0   155.8
Double DQN           199.2   500.0   171.3
Dueling DQN          500.0   500.0   500.0
Dueling Double DQN   500.0   172.6   435.8
```

### Cell 41
```text
mean Q  mean G (real)  bias Q-G (mean)    min    max  \
agent                                                                      
DQN                 100.60          71.68            28.92  19.44  35.24   
Double DQN          128.50          68.73            59.77  36.37  79.49   
Dueling DQN         126.28          98.87            27.41  22.00  36.29   
Dueling Double DQN   89.14          76.62            12.52   7.67  15.89   
                    bias at s0 (mean) > band ? (vs DQN)  
agent                                                    
DQN                             40.96                 -  
Double DQN                      61.87                no  
Dueling DQN                     27.12                no  
Dueling Double DQN              17.64               yes
```

### Cell 43
```text
DQN                    -> best seed 1 -> dqn_ex2_cartpole_dqn_best.pth
Double DQN             -> best seed 1 -> dqn_ex2_cartpole_double_best.pth
Dueling DQN            -> best seed 0 -> dqn_ex2_cartpole_dueling_best.pth
Dueling Double DQN     -> best seed 0 -> dqn_ex2_cartpole_duelingdouble_best.pth
```


## `notebooks/exercise_2/EX2_DDQN_Dueling_LunarLander.ipynb`

### Cell 26
```text
Exercise 1 files found in: /kaggle/input/notebooks/kamifiza/ex1-ablation-lunarlander
DQN                    seed 0 | reused from Exercise 1
DQN                    seed 1 | reused from Exercise 1
DQN                    seed 2 | reused from Exercise 1
DQN                    seed 0 | already done, skipped
DQN                    seed 1 | already done, skipped
DQN                    seed 2 | already done, skipped
Double DQN             seed 0 | train score   221.2 | 391572 env steps | 97878 gradient steps | 343 s elapsed
Double DQN             seed 1 | train score   249.0 | 394241 env steps | 98545 gradient steps | 713 s elapsed
Double DQN             seed 2 | train score   228.1 | 420873 env steps | 105203 gradient steps | 1116 s elapsed
Dueling DQN            seed 0 | train score   184.6 | 391645 env steps | 97896 gradient steps | 1586 s elapsed
Dueling DQN            seed 1 | train score   214.5 | 558759 env steps | 139674 gradient steps | 2340 s elapsed
Dueling DQN            seed 2 | train score   239.9 | 377459 env steps | 94349 gradient steps | 2800 s elapsed
Dueling Double DQN     seed 0 | train score   253.0 | 401696 env steps | 100409 gradient steps | 3297 s elapsed
Dueling Double DQN     seed 1 | train score   226.3 | 405004 env steps | 101236 gradient steps | 3806 s elapsed
Dueling Double DQN     seed 2 | train score   232.3 | 412175 env steps | 103028 gradient steps | 4354 s elapsed
```

### Cell 30
```text
seed 0  seed 1  seed 2   mean    min    max
variant                                                        
DQN                  231.9   228.5   240.3  233.6  228.5  240.3
Double DQN           221.2   249.0   228.1  232.8  221.2  249.0
Dueling DQN          184.6   214.5   239.9  213.0  184.6  239.9
Dueling Double DQN   253.0   226.3   232.3  237.2  226.3  253.0
```

### Cell 36
```text
DQN                    seed 0 | greedy   234.5 ±   41.8 | mean Q   55.29 | mean G   48.88 | bias   +6.40
DQN                    seed 1 | greedy   196.1 ±  108.3 | mean Q   49.83 | mean G   36.79 | bias  +13.04
DQN                    seed 2 | greedy   247.8 ±   28.6 | mean Q   62.95 | mean G   57.42 | bias   +5.54
Double DQN             seed 0 | greedy   232.8 ±   61.5 | mean Q   64.42 | mean G   53.71 | bias  +10.71
Double DQN             seed 1 | greedy   258.6 ±   16.5 | mean Q   61.47 | mean G   66.23 | bias   -4.76
Double DQN             seed 2 | greedy   232.3 ±   62.1 | mean Q   58.45 | mean G   48.11 | bias  +10.35
Dueling DQN            seed 0 | greedy   227.0 ±   50.4 | mean Q   72.88 | mean G   43.57 | bias  +29.30
Dueling DQN            seed 1 | greedy   225.1 ±   69.1 | mean Q   45.57 | mean G   51.80 | bias   -6.23
Dueling DQN            seed 2 | greedy   244.7 ±   32.8 | mean Q   62.30 | mean G   50.66 | bias  +11.63
Dueling Double DQN     seed 0 | greedy   242.1 ±   57.7 | mean Q   70.58 | mean G   50.86 | bias  +19.71
Dueling Double DQN     seed 1 | greedy   235.5 ±   45.1 | mean Q   54.49 | mean G   49.43 | bias   +5.06
Dueling Double DQN     seed 2 | greedy   199.1 ±   68.0 | mean Q   50.65 | mean G   41.00 | bias   +9.65
```

### Cell 38
```text
train mean  train min  train max  greedy mean  greedy min  \
variant                                                                         
DQN                      233.6      228.5      240.3        226.1       196.1   
Double DQN               232.8      221.2      249.0        241.2       232.3   
Dueling DQN              213.0      184.6      239.9        232.3       225.1   
Dueling Double DQN       237.2      226.3      253.0        225.6       199.1   
                    greedy max  Δ greedy vs ref > band ? (train)  \
variant                                                            
DQN                      247.8              0.0                -   
Double DQN               258.6             15.1               no   
Dueling DQN              244.7              6.2               no   
Dueling Double DQN       242.1             -0.6               no   
                   > band ? (greedy)  
variant                               
DQN                                -  
Double DQN                        no  
Dueling DQN                       no  
Dueling Double DQN                no
```

### Cell 39
```text
seed 0  seed 1  seed 2
DQN                  234.5   196.1   247.8
Double DQN           232.8   258.6   232.3
Dueling DQN          227.0   225.1   244.7
Dueling Double DQN   242.1   235.5   199.1
```

### Cell 41
```text
mean Q  mean G (real)  bias Q-G (mean)   min    max  \
agent                                                                     
DQN                  56.02          47.70             8.33  5.54  13.04   
Double DQN           61.45          56.02             5.43 -4.76  10.71   
Dueling DQN          60.25          48.68            11.57 -6.23  29.30   
Dueling Double DQN   58.57          47.10            11.47  5.06  19.71   
                    bias at s0 (mean) > band ? (vs DQN)  
agent                                                    
DQN                             23.76                 -  
Double DQN                       7.31                no  
Dueling DQN                      9.50                no  
Dueling Double DQN               9.87                no
```

### Cell 43
```text
DQN                    -> best seed 2 -> dqn_ex2_lunarlander_dqn_best.pth
Double DQN             -> best seed 1 -> dqn_ex2_lunarlander_double_best.pth
Dueling DQN            -> best seed 2 -> dqn_ex2_lunarlander_dueling_best.pth
Dueling Double DQN     -> best seed 0 -> dqn_ex2_lunarlander_duelingdouble_best.pth
```


## `notebooks/exercise_2/EX2_DDQN_Dueling_Pong.ipynb`

### Cell 9
```text
A.L.E: Arcade Learning Environment (version 0.12.1+8a8fafb)
[Powered by Stella]
observation space : Box(0, 255, (4, 84, 84), uint8)
action space      : Discrete(6)
state             : (4, 84, 84) uint8 | min 52 max 236
```

### Cell 10
```text
random agent: one game = 1049 agent steps, return -20
```

### Cell 28
```text
DQN                    seed 0 | reused from Exercise 1 (DQN hard (reference))
DQN                    seed 1 | reused from Exercise 1 (DQN hard (reference))
DQN                    seed 2 | reused from Exercise 1 (DQN hard (reference))
DQN                    seed 0 | already done, skipped
DQN                    seed 1 | already done, skipped
DQN                    seed 2 | already done, skipped
Double DQN             seed 0 | train score  -20.9 | 339 games | 290001 gradient steps | 1829 s elapsed
Double DQN             seed 1 | train score  -11.6 | 197 games | 290001 gradient steps | 3582 s elapsed
Double DQN             seed 2 | train score  -20.9 | 340 games | 290001 gradient steps | 5334 s elapsed
Dueling DQN            seed 0 | train score  -21.0 | 347 games | 290001 gradient steps | 7241 s elapsed
Dueling DQN            seed 1 | train score   -6.2 | 194 games | 290001 gradient steps | 9117 s elapsed
Dueling DQN            seed 2 | train score   -4.5 | 195 games | 290001 gradient steps | 10970 s elapsed
Dueling Double DQN     seed 0 | train score  -21.0 | 352 games | 290001 gradient steps | 13070 s elapsed
Dueling Double DQN     seed 1 | train score  -10.3 | 213 games | 290001 gradient steps | 15123 s elapsed
Dueling Double DQN     seed 2 | train score  -10.7 | 205 games | 290001 gradient steps | 17140 s elapsed
```

### Cell 32
```text
seed 0  seed 1  seed 2  mean   min   max
variant                                                     
DQN                  -20.9   -13.1   -21.0 -18.3 -21.0 -13.1
Double DQN           -20.9   -11.6   -20.9 -17.8 -20.9 -11.6
Dueling DQN          -21.0    -6.2    -4.6 -10.6 -21.0  -4.6
Dueling Double DQN   -21.0   -10.3   -10.6 -14.0 -21.0 -10.3
```

### Cell 38
```text
DQN                    seed 0 | greedy   -21.0 ±    0.0 | mean Q   -1.27 | mean G   -2.52 | bias   +1.25
DQN                    seed 1 | greedy   -13.1 ±    4.3 | mean Q    0.83 | mean G   -0.43 | bias   +1.25
DQN                    seed 2 | greedy   -21.0 ±    0.0 | mean Q   -1.30 | mean G   -2.52 | bias   +1.22
Double DQN             seed 0 | greedy   -21.0 ±    0.0 | mean Q   -2.04 | mean G   -2.52 | bias   +0.48
Double DQN             seed 1 | greedy    -7.0 ±    2.0 | mean Q    0.96 | mean G   -0.21 | bias   +1.18
Double DQN             seed 2 | greedy   -21.0 ±    0.0 | mean Q   -1.95 | mean G   -2.52 | bias   +0.57
Dueling DQN            seed 0 | greedy   -21.0 ±    0.0 | mean Q   -1.84 | mean G   -2.52 | bias   +0.68
Dueling DQN            seed 1 | greedy     6.8 ±    2.8 | mean Q    1.48 | mean G    0.05 | bias   +1.43
Dueling DQN            seed 2 | greedy    12.3 ±    4.6 | mean Q    1.79 | mean G    0.32 | bias   +1.48
Dueling Double DQN     seed 0 | greedy   -21.0 ±    0.0 | mean Q   -2.07 | mean G   -2.52 | bias   +0.45
Dueling Double DQN     seed 1 | greedy     0.7 ±   10.1 | mean Q    0.71 | mean G   -0.03 | bias   +0.73
Dueling Double DQN     seed 2 | greedy     1.4 ±    5.7 | mean Q    0.91 | mean G   -0.02 | bias   +0.93
```

### Cell 40
```text
train mean  train min  train max  greedy mean  greedy min  \
variant                                                                         
DQN                      -18.3      -21.0      -13.1        -18.3       -21.0   
Double DQN               -17.8      -20.9      -11.6        -16.3       -21.0   
Dueling DQN              -10.6      -21.0       -4.6         -0.6       -21.0   
Dueling Double DQN       -14.0      -21.0      -10.3         -6.3       -21.0   
                    greedy max  Δ greedy vs ref > band ? (train)  \
variant                                                            
DQN                      -13.0              0.0                -   
Double DQN                -7.0              2.0               no   
Dueling DQN               12.4             17.7               no   
Dueling Double DQN         1.4             12.1               no   
                   > band ? (greedy)  
variant                               
DQN                                -  
Double DQN                        no  
Dueling DQN                       no  
Dueling Double DQN                no
```

### Cell 41
```text
seed 0  seed 1  seed 2
DQN                  -21.0   -13.0   -21.0
Double DQN           -21.0    -7.0   -21.0
Dueling DQN          -21.0     6.8    12.4
Dueling Double DQN   -21.0     0.7     1.4
```

### Cell 43
```text
mean Q  mean G (real)  bias Q-G (mean)   min   max  \
agent                                                                    
DQN                  -0.58          -1.82             1.24  1.22  1.25   
Double DQN           -1.01          -1.75             0.74  0.48  1.18   
Dueling DQN           0.48          -0.72             1.20  0.68  1.48   
Dueling Double DQN   -0.15          -0.85             0.71  0.45  0.93   
                    bias at s0 (mean) > band ? (vs DQN)  
agent                                                    
DQN                              0.84                 -  
Double DQN                       0.23                no  
Dueling DQN                      1.18                no  
Dueling Double DQN               0.56               yes
```

### Cell 45
```text
DQN                    -> best seed 1 -> dqn_ex2_pong_dqn_best.pth
Double DQN             -> best seed 1 -> dqn_ex2_pong_double_best.pth
Dueling DQN            -> best seed 2 -> dqn_ex2_pong_dueling_best.pth
Dueling Double DQN     -> best seed 2 -> dqn_ex2_pong_duelingdouble_best.pth
```

### Cell 46
```text
best Pong agent: Dueling DQN (seed 2) | greedy 12.3
Random agent: 1 - 21 (945 steps) | Dueling DQN (seed 2): 21 - 6 (2442 steps)
saved video.mp4 (0.6 MB)
```


## `notebooks/exercise_3/EX3_CustomEnv.ipynb`

### Cell 19
```text
v0 | random | return -0.859 | success 0.36 | len 26.7 | len/BFS 9.60
v0 | bfs    | return +0.959 | success 1.00 | len 5.1 | len/BFS 1.00
v1 | random | return -0.743 | success 0.42 | len 25.9 | len/BFS 6.64
v1 | bfs    | return +1.133 | success 1.00 | len 5.1 | len/BFS 1.00
v2 | random | return -1.018 | success 0.54 | len 48.8 | len/BFS 11.72
v2 | bfs    | return +0.955 | success 1.00 | len 5.5 | len/BFS 1.10
  version  policy  return_mean  success_rate  length_mean  length_over_bfs
0      v0  random      -0.8590          0.36        26.68         9.601332
1      v0     bfs       0.9592          1.00         5.08         1.000000
2      v1  random      -0.7432          0.42        25.92         6.638610
3      v1     bfs       1.1332          1.00         5.08         1.000000
4      v2  random      -1.0180          0.54        48.76        11.715968
5      v2     bfs       0.9552          1.00         5.48         1.097968
```

### Cell 21
```text
v0 | DQN          seed 0 | already done, skipped
v0 | DQN          seed 1 | already done, skipped
v0 | DQN          seed 2 | already done, skipped
v0 | Double DQN   seed 0 | already done, skipped
v0 | Double DQN   seed 1 | already done, skipped
v0 | Double DQN   seed 2 | already done, skipped
v0 | Dueling DQN  seed 0 | already done, skipped
v0 | Dueling DQN  seed 1 | already done, skipped
v0 | Dueling DQN  seed 2 | already done, skipped
v1 | DQN          seed 0 | already done, skipped
v1 | DQN          seed 1 | already done, skipped
v1 | DQN          seed 2 | already done, skipped
v1 | Double DQN   seed 0 | already done, skipped
v1 | Double DQN   seed 1 | already done, skipped
v1 | Double DQN   seed 2 | already done, skipped
v1 | Dueling DQN  seed 0 | already done, skipped
v1 | Dueling DQN  seed 1 | already done, skipped
v1 | Dueling DQN  seed 2 | already done, skipped
v2 | DQN          seed 0 | already done, skipped
v2 | DQN          seed 1 | already done, skipped
v2 | DQN          seed 2 | already done, skipped
v2 | Double DQN   seed 0 | already done, skipped
v2 | Double DQN   seed 1 | already done, skipped
v2 | Double DQN   seed 2 | already done, skipped
v2 | Dueling DQN  seed 0 | already done, skipped
v2 | Dueling DQN  seed 1 | already done, skipped
v2 | Dueling DQN  seed 2 | already done, skipped
```

### Cell 27
```text
v0 | DQN          seed 0 | greedy +0.721 | succ 0.90 | len  18.8 | BFS  4.7 | len/BFS 4.03
v0 | DQN          seed 1 | greedy +0.728 | succ 0.90 | len  18.1 | BFS  4.7 | len/BFS 3.88
v0 | DQN          seed 2 | greedy +0.958 | succ 1.00 | len   5.2 | BFS  4.7 | len/BFS 1.11
v0 | Double DQN   seed 0 | greedy +0.952 | succ 1.00 | len   5.8 | BFS  4.7 | len/BFS 1.24
v0 | Double DQN   seed 1 | greedy +0.952 | succ 1.00 | len   5.8 | BFS  4.7 | len/BFS 1.24
v0 | Double DQN   seed 2 | greedy +0.963 | succ 1.00 | len   4.7 | BFS  4.7 | len/BFS 1.00
v0 | Dueling DQN  seed 0 | greedy +0.963 | succ 1.00 | len   4.7 | BFS  4.7 | len/BFS 1.00
v0 | Dueling DQN  seed 1 | greedy +0.846 | succ 0.95 | len  11.3 | BFS  4.7 | len/BFS 2.44
v0 | Dueling DQN  seed 2 | greedy +0.963 | succ 1.00 | len   4.7 | BFS  4.7 | len/BFS 1.00
v1 | DQN          seed 0 | greedy -1.340 | succ 0.00 | len 144.0 | BFS  4.7 | len/BFS 30.97
v1 | DQN          seed 1 | greedy -1.400 | succ 0.00 | len 144.0 | BFS  4.7 | len/BFS 30.97
v1 | DQN          seed 2 | greedy -1.340 | succ 0.00 | len 144.0 | BFS  4.7 | len/BFS 30.97
v1 | Double DQN   seed 0 | greedy +1.132 | succ 1.00 | len   5.0 | BFS  4.7 | len/BFS 1.09
v1 | Double DQN   seed 1 | greedy +1.136 | succ 1.00 | len   4.7 | BFS  4.7 | len/BFS 1.00
v1 | Double DQN   seed 2 | greedy +1.136 | succ 1.00 | len   4.7 | BFS  4.7 | len/BFS 1.00
v1 | Dueling DQN  seed 0 | greedy +1.136 | succ 1.00 | len   4.7 | BFS  4.7 | len/BFS 1.00
v1 | Dueling DQN  seed 1 | greedy +0.741 | succ 0.85 | len  25.2 | BFS  4.7 | len/BFS 5.43
v1 | Dueling DQN  seed 2 | greedy +0.995 | succ 0.95 | len  12.4 | BFS  4.7 | len/BFS 2.68
v2 | DQN          seed 0 | greedy -0.326 | succ 0.55 | len  40.0 | BFS  4.7 | len/BFS 8.61
v2 | DQN          seed 1 | greedy +0.373 | succ 0.85 | len  24.6 | BFS  4.7 | len/BFS 5.30
v2 | DQN          seed 2 | greedy -0.504 | succ 0.50 | len  57.1 | BFS  4.7 | len/BFS 12.29
v2 | Double DQN   seed 0 | greedy +0.179 | succ 0.70 | len  25.6 | BFS  4.7 | len/BFS 5.49
v2 | Double DQN   seed 1 | greedy +0.131 | succ 0.70 | len  24.4 | BFS  4.7 | len/BFS 5.25
v2 | Double DQN   seed 2 | greedy +0.026 | succ 0.65 | len  31.8 | BFS  4.7 | len/BFS 6.84
v2 | Dueling DQN  seed 0 | greedy -0.288 | succ 0.60 | len  44.6 | BFS  4.7 | len/BFS 9.60
v2 | Dueling DQN  seed 1 | greedy +0.263 | succ 0.75 | len  13.7 | BFS  4.7 | len/BFS 2.95
v2 | Dueling DQN  seed 2 | greedy -0.887 | succ 0.60 | len  40.7 | BFS  4.7 | len/BFS 8.75
   version        agent  seed  greedy  success  length   bfs  length_over_bfs  \
0       v0          DQN     0  0.7215     0.90   18.75  4.65         4.032258   
1       v0          DQN     1  0.7285     0.90   18.05  4.65         3.881720   
2       v0          DQN     2  0.9585     1.00    5.15  4.65         1.107527   
3       v0   Double DQN     0  0.9525     1.00    5.75  4.65         1.236559   
4       v0   Double DQN     1  0.9525     1.00    5.75  4.65         1.236559   
5       v0   Double DQN     2  0.9635     1.00    4.65  4.65         1.000000   
6       v0  Dueling DQN     0  0.9635     1.00    4.65  4.65         1.000000   
7       v0  Dueling DQN     1  0.8460     0.95   11.35  4.65         2.440860   
8       v0  Dueling DQN     2  0.9635     1.00    4.65  4.65         1.000000   
9       v1          DQN     0 -1.3400     0.00  144.00  4.65        30.967742   
10      v1          DQN     1 -1.4000     0.00  144.00  4.65        30.967742   
11      v1          DQN     2 -1.3400     0.00  144.00  4.65        30.967742   
12      v1   Double DQN     0  1.1320     1.00    5.05  4.65         1.086022   
13      v1   Double DQN     1  1.1360     1.00    4.65  4.65         1.000000   
14      v1   Double DQN     2  1.1360     1.00    4.65  4.65         1.000000   
15      v1  Dueling DQN     0  1.1360     1.00    4.65  4.65         1.000000   
16      v1  Dueling DQN     1  0.7410     0.85   25.25  4.65         5.430108   
17      v1  Dueling DQN     2  0.9950     0.95   12.45  4.65         2.677419   
18      v2          DQN     0 -0.3260     0.55   40.05  4.65         8.612903   
19      v2          DQN     1  0.3735     0.85   24.65  4.65         5.301075   
20      v2          DQN     2 -0.5035     0.50   57.15  4.65        12.290323   
21      v2   Double DQN     0  0.1790     0.70   25.55  4.65         5.494624   
22      v2   Double DQN     1  0.1310     0.70   24.40  4.65         5.247312   
23      v2   Double DQN     2  0.0260     0.65   31.80  4.65         6.838710   
24      v2  Dueling DQN     0 -0.2880     0.60   44.65  4.65         9.602151   
25      v2  Dueling DQN     1  0.2630     0.75   13.70  4.65         2.946237   
26      v2  Dueling DQN     2 -0.8875     0.60   40.70  4.65         8.752688   
    train_score  
0       -0.7231  
1        0.8882  
2        0.0852  
3        0.8572  
4        0.9178  
5        0.9388  
6        0.9289  
7        0.9262  
8        0.9398  
9       -1.1110  
10      -1.5832  
11      -1.4086  
12       1.1168  
13       1.1144  
14       1.1312  
15       1.1242  
16       0.2638  
17       1.0864  
18      -0.3154  
19      -0.3798  
20      -0.4624  
21      -0.1410  
22      -0.2004  
23      -0.0641  
24      -0.3005  
25      -0.2628  
26      -0.5758
```

### Cell 28
```text
version        agent               train_score                    greedy  \
0      v0          DQN    0.083  [-0.723, 0.888]     0.803  [0.721, 0.958]   
1      v0   Double DQN     0.905  [0.857, 0.939]     0.956  [0.952, 0.963]   
2      v0  Dueling DQN     0.932  [0.926, 0.940]     0.924  [0.846, 0.963]   
3      v1          DQN  -1.368  [-1.583, -1.111]  -1.360  [-1.400, -1.340]   
4      v1   Double DQN     1.121  [1.114, 1.131]     1.135  [1.132, 1.136]   
5      v1  Dueling DQN     0.825  [0.264, 1.124]     0.957  [0.741, 1.136]   
6      v2          DQN  -0.386  [-0.462, -0.315]   -0.152  [-0.504, 0.373]   
7      v2   Double DQN  -0.135  [-0.200, -0.064]     0.112  [0.026, 0.179]   
8      v2  Dueling DQN  -0.380  [-0.576, -0.263]   -0.304  [-0.887, 0.263]   
                 success                       length  \
0  0.933  [0.900, 1.000]      13.983  [5.150, 18.750]   
1  1.000  [1.000, 1.000]        5.383  [4.650, 5.750]   
2  0.983  [0.950, 1.000]       6.883  [4.650, 11.350]   
3  0.000  [0.000, 0.000]  144.000  [144.000, 144.000]   
4  1.000  [1.000, 1.000]        4.783  [4.650, 5.050]   
5  0.933  [0.850, 1.000]      14.117  [4.650, 25.250]   
6  0.633  [0.500, 0.850]     40.617  [24.650, 57.150]   
7  0.683  [0.650, 0.700]     27.250  [24.400, 31.800]   
8  0.650  [0.600, 0.750]     33.017  [13.700, 44.650]   
            length_over_bfs  
0     3.007  [1.108, 4.032]  
1     1.158  [1.000, 1.237]  
2     1.480  [1.000, 2.441]  
3  30.968  [30.968, 30.968]  
4     1.029  [1.000, 1.086]  
5     3.036  [1.000, 5.430]  
6    8.735  [5.301, 12.290]  
7     5.860  [5.247, 6.839]  
8     7.100  [2.946, 9.602]
```

### Cell 30
```text
v0 | DQN          -> best seed 2 -> models_ex3/ex3_v0_dqn_best.pth
v0 | Double DQN   -> best seed 2 -> models_ex3/ex3_v0_double_best.pth
v0 | Dueling DQN  -> best seed 0 -> models_ex3/ex3_v0_dueling_best.pth
v1 | DQN          -> best seed 0 -> models_ex3/ex3_v1_dqn_best.pth
v1 | Double DQN   -> best seed 1 -> models_ex3/ex3_v1_double_best.pth
v1 | Dueling DQN  -> best seed 0 -> models_ex3/ex3_v1_dueling_best.pth
v2 | DQN          -> best seed 1 -> models_ex3/ex3_v2_dqn_best.pth
v2 | Double DQN   -> best seed 0 -> models_ex3/ex3_v2_double_best.pth
v2 | Dueling DQN  -> best seed 1 -> models_ex3/ex3_v2_dueling_best.pth
```
