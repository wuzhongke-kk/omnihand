"""Fit a one-decision offline RL policy from paired physical action returns."""

import numpy as np


def accepted(result):
    boundaries = [row['interval'] for row in result['boundaries']]
    return (
        result['failure'] is None
        and result['reference_tick'] == 90850
        and boundaries == [48, 49, 50]
        and result['native_speed_compliant']
        and result.get('original_workspace_compliant', True)
        and result['original_event_failures'] == 0
        and result['planned_turn_endpoints']['50']['stable_s'] >= .1
    )


def fit(cases, actions):
    observations, rewards = [], []
    for case in cases:
        results = case['results']
        decisions = [results[action]['release48_decision'] for action in actions]
        if any(decision['action'] != action for decision, action in zip(decisions, actions)):
            raise ValueError('wrong action in physical return')
        obs = np.asarray([decision['observation'] for decision in decisions])
        if not np.all(obs == obs[0]):
            raise ValueError('action groups diverged before the same decision')
        observations.append(obs[0])
        rewards.append([
            -results[action]['new_physics_steps']/1000 if accepted(results[action]) else -15.
            for action in actions
        ])
    if not any(score > -15. for pair in rewards for score in pair):
        raise ValueError('no qualified training outcome')
    x, y = np.asarray(observations), np.asarray(rewards)
    weights = np.zeros((len(actions), x.shape[1]))
    # All action returns are measured at every training context. Optimize
    # their exact softmax-weighted expectation, not a learned value estimate.
    advantages = y - y.mean(axis=1, keepdims=True)
    scale = max(float(np.std(advantages)), .08)
    centered = advantages / scale
    updates = 240
    for _ in range(updates):
        scores = x @ weights.T
        probs = np.exp(scores - scores.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        advantage = centered - (probs * centered).sum(axis=1, keepdims=True)
        grad = (probs*advantage).T @ x / len(x) - .01*weights
        weights += .12*grad
    return {
        'mode': 'policy', 'actions': actions, 'weights': weights.tolist(),
        'training_case_rewards': y.tolist(), 'offline_gradient_updates': updates,
        'physical_decisions_in_training_data': len(cases)*len(actions),
        'train_greedy_actions': [actions[i] for i in np.argmax(x @ weights.T, axis=1)],
    }
