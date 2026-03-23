function [accuracy]=ADRVFL_func(test_data,train_data,funpara,T,eta,max_iter)

X_tr=train_data(:,1:end-1); Y_tr=train_data(:,end);
Y_tr2=Y_tr;
X_ts=test_data(:,1:end-1); Y_ts=test_data(:,end);
Y_ts(Y_ts==0)=-1;
tic;
n_tr=size(X_tr,1);

w=ones(1,n_tr)/n_tr; 
alpha_old=ones(1,T)/T;  alpha_old2=ones(1,T)/T;  alpha=alpha_old2;
f_old=zeros(1,n_tr);

for t=1:T
    if t>1
        % Train classifier c_k using the data samples according to w
        rand_num=rand(1,n_tr);
        cw=cumsum(w);
        ind=zeros(1,n_tr);
        for i=1:n_tr
            % Find which bin the random number falls into
            loc=max(find(rand_num(i)>cw))+1;
            if isempty(loc)
                ind(i)=1;
            else
                ind(i)=loc;
            end
        end
    else
        ind=1:n_tr;
    end
    rvfl{t}=RVFL_train(X_tr(ind,:),Y_tr(ind,:),funpara);
    ypred{t}=RVFL_test(X_tr,rvfl{t});
    labels(t,:)=ypred{t}.labels';
    % bata=[];
    predictedY=labels(t,:)';
    beta=find(predictedY~=Y_tr);
    epsilon(t)=sum(w(beta));                  %size(beta,1)/n_tr;
    f_old=f_old+alpha_old(t)*labels(t,:);
    if epsilon(t)==0
        break
    end
 %% 
    for j=1:max_iter
        s(t)=eta/(1-exp(-eta))*((epsilon(t)-1)*exp(-alpha_old(t)-eta*exp(-alpha_old(t)))+epsilon(t)*exp(alpha_old(t)-eta*exp(alpha_old(t))));
        H(t)=eta/(1-exp(-eta))*((1-epsilon(t))*exp(-alpha_old(t)-eta*exp(-alpha_old(t)))*(1-eta*exp(-alpha_old(t)))+epsilon(t)*exp(alpha_old(t)-eta*exp(alpha_old(t)))*(1-eta*exp(alpha_old(t))));
        alpha(t)=alpha_old(t)-s(t)/H(t);
        alpha_old(t)=alpha(t);
    end
    w=w.*((exp(-3/2*eta*exp(-f_old.*Y_tr2')).^(exp(-alpha(t)*(predictedY.*Y_tr2)')-1)).*exp(-alpha(t)*(predictedY.*Y_tr2)'));
    w=w/sum(w);
end
train_time=toc;
% Resutls
model.rvfl=rvfl;
model.alpha=alpha;
model.labels=labels;
model.E=epsilon;

%% testing data
predictedlabel_testdata=ADRVFL_func_test(X_ts,model);
predit_Y_test=predictedlabel_testdata.labels;

% [accuracy, auc, sensitivity, specificity, gmean, fmeasure, fp,tp,fn,tn]=metric_calc(predit_Y_test,Y_ts);
n_ts=length(test_data);
accuracy=sum(predit_Y_test==Y_ts)/n_ts;
end

function ypred=ADRVFL_func_test(X_ts,rvfl_ada)

rvfl=rvfl_ada.rvfl;
alpha=rvfl_ada.alpha;
T=length(rvfl);
n_ts=size(X_ts,1);
for t=1:T
    ypreds{t}=RVFL_test(X_ts,rvfl{t});
end


if length(alpha)<T
    T=length(alpha);
end
tmp=zeros(1,n_ts);
for t=1:T
    tmp=tmp+alpha(t)*ypreds{t}.labels';
end
ypred.values=tmp';
ypred.labels=sign(tmp)';
end