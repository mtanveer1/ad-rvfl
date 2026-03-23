function Ypred = RVFL_test(X,model)

beta = model.beta;
W = model.W;
b = model.b;

Nsample = size(X,1);

X1 = X*W+repmat(b,Nsample,1);

X1 = max(0,X1); %relu

X = [X,X1];
X=[X,ones(Nsample,1)];
rawScore = X*beta;

%softmax to generate probabilites
rawScore_temp1 = bsxfun(@minus,rawScore,max(rawScore,[],2));
num = exp(rawScore_temp1);
dem = sum(num,2);
prob_scores = bsxfun(@rdivide,num,dem);
[~,indx] = max(prob_scores,[],2);
indx(indx(:)==1)=-1;
indx(indx(:)==2)=1;
Ypred.labels=indx;
end
%EOF
