clc; clear all; close all;
load('Train.txt')
load('Test.txt')
rng(1)
[samples_train, features_train]=size(Train);
[samples_test, features_test]=size(Train);
samples=samples_train+samples_test;
features=features_train+features_test;
FunPara.c_1=1;
FunPara.N=23;
T=20;eta=0.1;max_iter=20;
[accuracy] =  ADRVFL_func(Test,Train,FunPara,T,eta,max_iter);
                 
accuracy