
#%%
import jax
import jax.numpy as jnp
from datadiver.library.dataset_utils import load_dataset_json, fit_dataset_subjects
from datadiver.library import neuro_dataset
from datadiver.library.jax_model_fitting import evaluate_choice_prediction_model
import matplotlib.pyplot as plt
import os


#%% load the dataset
dataset = load_dataset_json('monkey_bandit.json')


#%% split this dataset into even and odd sessions

dict1, dict2 = {}, {}

for key, val in dataset.dictionary.items():
    print(key, len(val))
    if key == "scalar_names":
        dict1[key], dict2[key] = val, val
    else:
        dict1[key], dict2[key] = val[::2], val[1::2]

dataset1, dataset2 = [neuro_dataset.BehavioralChoiceDataset.from_dictionary(
      dictionary,
      agent_signature=dataset.agent_signature,
      task_type=dataset.task_type,
      has_subject_index=dataset.has_subject_index)
      for dictionary in [dict1, dict2]
  ]


#%% write some code for cross-validation

def eval_model(prms, agent_fun, data):
    """evaluate agent_fun with prms when applied to all subjects in data"""
    nls = []
    # loop through subjects
    for idx, sid in enumerate(data.subject_ids):
        subj_ds = dataset.get_subject(sid)
        cp_ds = subj_ds.to_choice_prediction_dataset()
        new_nl = evaluate_choice_prediction_model(agent_fun, cp_ds, prms[idx])[0]
        nls.append(new_nl)

    return nls

def eval_function(agent_fun, **kwargs):
    """evaluate agent_fun in cross-validation"""
    train_nls, test_nls, prms = [], [], []

    for d1, d2 in [(dataset1, dataset2), (dataset2, dataset1)]:
        res_train = fit_dataset_subjects(d1, agent_fun, **kwargs) # fit to training data
        train_nls.append(res_train["normalized_likelihood_by_subject"]) 
        new_prms = res_train["params_by_subject"]
        prms.append(new_prms)

        test_nls.append(eval_model(new_prms, agent_fun, d2)) # test in cross-validation


    return jnp.array(train_nls), jnp.array(test_nls), jnp.array(prms)


#%% implement model

def Kris_model(params, choice, reward, novel_option, agent_state):
    """
    Agent state:
    Q_0/1/2: Q values for the three options
    new_count: number of trials since a new option last appeared
    newest_arm: identity of the stimuli that appeared most recently

    Parameters:
    learning_rate: learning rate for Q values (restricted to [0,1])
    beta: inverse temperature parameter for value component (restricted to R+)
    forget: rate of Q value decay (restricted to [0, 1])
    q_init: initial q value used for both beginning of trial and new stimuli
    stay: additional pressure to re-pick the most recent choice
    novel_mag: magnitude of 'novelty' bias
    novel_decay: rate at which novelty wears off (restricted to R+)
    forget_target: the value that Q-values decay towards when they are not chosen

    """

    n_choice = 3 # number of available choices

    # extract parameters
    learning_rate, beta, forget, q_init, stay, novel_mag, novel_decay, forget_target = params

    # transform parameters
    novel_mag = jax.nn.softplus(novel_mag)
    beta = jax.nn.softplus(beta)
    learning_rate = jax.nn.sigmoid(learning_rate)
    forget = jax.nn.sigmoid(forget)
    novel_decay = jax.nn.softplus(novel_decay)

    # If it's the first trial in a session, initialize agent_state and return.
    if agent_state is None:
        agent_state = jnp.array([q_init]*3 + [0, -1])
        return agent_state[:3], agent_state

    # define some useful variables
    novel_1hot = jax.nn.one_hot(novel_option, n_choice) # 1 for novel option, 0 for others
    stable_1hot = 1 - novel_1hot # 1 for retained option, 0 for novel
    novel = novel_1hot.sum() # is there a new option?
    choice_1hot = jax.nn.one_hot(choice, n_choice) # 1 for chosen, 0 for others

    # extract agent state
    qs = agent_state[:3] 
    new_count = (1-novel)*(agent_state[3]+1) # how many trials since a new option?
    newest_arm = novel*novel_option + (1-novel)*agent_state[4] # which arm was most recently added?
    newest_1hot = jax.nn.one_hot(newest_arm, n_choice)

    # Update Q for chosen action.
    qs = qs + learning_rate * choice_1hot * (reward - qs)

    # Forgetting on unchosen options only.
    qs = jnp.where(choice_1hot, qs, qs * (1 - forget) + forget*forget_target)

    # Reset value of novel option to q_init
    qs = jnp.where(novel_1hot, q_init, qs)

    # then store new agent state
    agent_state = jnp.concatenate([qs, jnp.array([new_count, newest_arm])])

    # bias towards repeating a choice if it was not replaced
    repeat_bonus = stay * choice_1hot * stable_1hot

    # exponentially decaying novelty bonus towards most recently added option
    novelty_bonus = novel_mag * jnp.exp( - novel_decay * new_count)  * newest_1hot

    # compute final logits
    choice_logits = beta * qs + repeat_bonus + novelty_bonus

    return choice_logits, agent_state


#%% evaluate the function in crossvalidation
res = eval_function(Kris_model, n_params = 8)


# %% plot training vs. test likelihood
nl_train = res[0].mean(0)
nl_test = res[1].mean(0)

plt.figure(figsize = (4,4))
plt.plot(nl_train, nl_train, color = "k", ls = "--")
plt.scatter(nl_train, nl_test)
plt.show()
plt.close()

#%% plot the distributions of all of fitted model parameters
for param in res[2].transpose(2,0,1):
    plt.figure(figsize = (3,2))
    plt.hist(param.flatten(), bins=5) # flattened across fits to even/odd sessions
    plt.show()
    plt.close()

