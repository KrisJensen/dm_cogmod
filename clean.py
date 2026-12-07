
#%%
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from datadiver.library import neuro_dataset
from datadiver.library import dataset_utils
from datadiver.library.jax_model_fitting import evaluate_choice_prediction_model


#%% load dataset
dataset = dataset_utils.load_dataset_json('rat_bandit.json')

#%% split into even/odd sessions
dict_even = {}
dict_odd = {}
for key, val in dataset.dictionary.items(): # iterate through quantities in full dataset
    if key == "scalar_names": # same for all sessions
        dict_even[key] = val
        dict_odd[key] = val
    else:
        dict_even[key] = val[::2] # even sessions
        dict_odd[key] = val[1::2] # odd sessions

# construct dataset objects
dataset0, dataset1 = [neuro_dataset.BehavioralChoiceDataset.from_dictionary(dictionary,
      agent_signature=dataset.agent_signature, task_type=dataset.task_type, has_subject_index=dataset.has_subject_index,
  ) for dictionary in [dict_even, dict_odd]]



#%% write some eval code

def eval_dataset(data, prms, agent_fun):
    """compute normalised log likelihood across subjects in 'data'"""
    nls = []
    for idx, sid in enumerate(data.subject_ids): # for each subject
        subj_ds = data.get_subject(sid) # get the data
        cp_ds = subj_ds.to_choice_prediction_dataset() # construct choice prediction dataset
        nls.append(evaluate_choice_prediction_model(agent_fun, cp_ds, prms[idx])[0]) # evaluate
    return nls

def eval(agent_fun, **kwargs):
    """perform two-fold cross-validation of agent_fun"""

    train_nls, test_nls, train_prms = [], [], []
    for (d1, d2) in [(dataset0, dataset1), (dataset1, dataset0)]: # for each split

        # fit training data
        res_train = dataset_utils.fit_dataset_subjects(d1, agent_fun, max_attempts_grad_descent=50, **kwargs)
        prms = res_train['params_by_subject']
        train_nls.append(res_train['normalized_likelihood_by_subject'])

        # eval test data
        test_nls.append(eval_dataset(d2, prms, agent_fun))
        train_prms.append(prms)
    
    return jnp.array(train_nls), jnp.array(test_nls), jnp.array(train_prms)

#%% implement our cognitive model

def kris_model(params, choice, reward, agent_state):
    """
    Agent State:
    Ql: Q value for left choice
    Qr: Q value for right choice
    lefts: number of left choices in a row
    rights: number of right choices in a row

    Parameters:
    bias: bias towards left
    lr_w: learning rate for wins (restricted to [0, 1])
    lr_l: learning rate for losses (restricted to [0, 1])
    beta: softmax temperature for Q values
    stubborn_thresh: number of repeated choices for stickiness to kick in (restricted to [-2, 8])
    stubborn_temp: temperature for repetition effect
    stub_steep: steepness of repetition effect
    forget: forgetting rate for Q values
    lr_c: learning rate multiplier for non-chosen option
    """

    # extract parameters
    bias, lr_w, lr_l, beta, forget, stubborn_thresh, stubborn_temp, stub_steep, stick = params

    # we start by transforming the parameters to a reasonable initial distribution and range
    lr_w, lr_l, forget = [jax.nn.sigmoid(val-0.5) for val in [lr_w, lr_l, forget]] # (0, 1)
    bias = bias/2 # N(0, 0.5)
    beta = beta + 1 # N(1,1)
    stubborn_thresh = stubborn_thresh * 2 + 3 # N(3, 2)
    stubborn_temp = stubborn_temp*0.5+0.5 # N(0.5,0.5)
    stub_steep = stub_steep/2 + 1 # N(1, 0.5)
    stick = stick/0.5+0.5

    bias_arr = jnp.array([bias,-bias])
    if agent_state is None:
        agent_state = jnp.array([0., 0., 0., 0.]) # initialise to zeros
        return bias_arr, agent_state

    # extract agent state
    Ql, Qr, lefts, rights = agent_state

    # compute some useful quantities about current trial
    left, right = (1-choice), choice # 1 if chosen, 0 if not

    # counter number of repeated choices and compute 'stubbornness' term.
    lefts = left*lefts + left # how many lefts in a row now?
    rights = right*rights + right # how many rights in a row now?
    sticks = stubborn_temp*jax.nn.sigmoid(stub_steep*(jnp.array([lefts,rights])-stubborn_thresh)) # how sticky am I?
    sticks = sticks + stick * jnp.array([left, right])

    # now compute appropriate learning rates
    lr_eff = reward*lr_w + (1-reward)*lr_l # effective learning rate depends on win vs. loss
    lr_l, lr_r = left*lr_eff, right*lr_eff # learning rates for left/right Q value
    signed_rew = 2*reward-1 # +1 if rewarded, -1 if not rewarded

    # now compute Q value updates
    Ql, Qr = Ql*(1-forget), Qr*(1-forget) # forget some of the Q values at a learned rate
    Ql = Ql + lr_l*(signed_rew - Ql) # update 'left' Q value
    Qr = Qr + lr_r*(signed_rew - Qr) # update 'right' Q value
    agent_state = jnp.array([Ql,Qr,lefts,rights]) # store updated agent state

    # compute final logits
    logits = beta*jnp.array([Ql,Qr]) + sticks + bias_arr

    return logits, agent_state


#%% now fit our model in cross-validation
fitting_result = eval(kris_model, n_params=9) # fit the model


# %% plot training vs. test likelihood
nl_train = fitting_result[0].mean(0)
nl_test = fitting_result[1].mean(0)

plt.figure(figsize = (4,4))
plt.plot(nl_train, nl_train, color = "k", ls = "--")
plt.scatter(nl_train, nl_test)
plt.show()
plt.close()

#%% plot the distributions of all of our parameters
for param in fitting_result[2].transpose(2,0,1):
    plt.figure(figsize = (3,2))
    plt.hist(param.flatten(), bins=5) # just flatten across even/odd for now
    plt.show()
    plt.close()


#%% plot the implied 'stickiness' curves

# extract and transform the appropriate parameters
stubborn_thresh, stubborn_temp, stub_steep = fitting_result[2][0][:, 5:8].T
stubborn_thresh = stubborn_thresh * 2 + 3 # N(3, 2)
stubborn_temp = stubborn_temp*0.5+0.5 # N(0.5,0.5)
stub_steep = stub_steep/2 + 1 # N(1, 0.5)

# compute the implied value effect
xs = jnp.linspace(-5, 10, 101)
ys = stubborn_temp[:, None] * jax.nn.sigmoid(stub_steep[:, None]*(xs[None, :]-stubborn_thresh[:, None]))

# plot the result
plt.figure(figsize = (6, 3))
for i in range(ys.shape[0]):
    plt.plot(xs, ys[i], alpha=0.5)
plt.xlabel("number of consecutive choices")
plt.ylabel("stickiness")
plt.xlim(-5, 10)
plt.show()
plt.close()


# %%
