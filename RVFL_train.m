function [model,train_accuracy,train_time] = RVFL_train(trainX,trainY,option)

N = option.N;
C = option.c_1;
s = 1;
[Nsample,Nfea] = size(trainX);

U_dataY_train = [-1,1];
nclass=2; %Total number of class (Classification Problem)
dataY_train_temp = zeros(numel(trainY),nclass); %constructed a zero matrix of order [(Total no. of samples) times (No of class)]

% 0-1 coding for the target
for i=1:nclass %loop runs column wise
    idx = trainY==U_dataY_train(i);
    dataY_train_temp(idx,i)=1;
end

tic

W = (rand(Nfea,N)*2*s-1);
b = s*rand(1,N);
X1 = trainX*W+repmat(b,Nsample,1);


X1 = max(0,X1);  %%relu
X = [trainX,X1]; 
X = [X,ones(Nsample,1)]; %bias in the output layer

if size(X,2)<Nsample
    beta = (eye(size(X,2))*(1/C)+X'*X) \ X'*dataY_train_temp;
else
    beta = X'*((eye(size(X,1))*(1/C)+X*X') \ dataY_train_temp);
end

model.beta = beta; %output weights
model.W = W; %input-hidden layer weights
model.b = b; %hidden layer bias

trainY_temp = X*beta; %output of RVFL

train_time=toc;

%softmax to generate probabilites
trainY_temp1 = bsxfun(@minus,trainY_temp,max(trainY_temp,[],2)); %for numerical stability
num = exp(trainY_temp1);
dem = sum(num,2);
prob_scores = bsxfun(@rdivide,num,dem);
[~,indx] = max(prob_scores,[],2);
[~, ind_corrClass] = max(dataY_train_temp,[],2);
train_accuracy = mean(indx == ind_corrClass)*100;

end
%EOF