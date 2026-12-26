"""Compare native and captured T800 control intervals from identical free-flight state."""
import torch

from supermimic.adapters.mjlab import CaptureEnv, PhysicsCollector
from supermimic.adapters.physics_graph import PhysicsGraph
from supermimic.cli import apply_encoder_bias_obs_cfg, configure_defaults
from supermimic.core.state import pack


@torch.no_grad()
def check(env):
    collector = PhysicsCollector(env, context_mode='compact')
    action = env.action_manager.action
    sim = env.sim
    for _ in range(3):
        collector.step(torch.zeros_like(action))
    graph = PhysicsGraph(env)
    # Isolate integration from nondeterministic ground contacts and terrain sampling.
    robot = env.scene['robot']
    sim.data.qpos[:, 2] = env.scene.env_origins[:, 2] + 4.
    sim.data.qpos[:, 3:7] = action.new_tensor([1., 0., 0., 0.])
    sim.data.qpos[:, robot.indexing.joint_q_adr.long()] = robot.data.default_joint_pos
    sim.data.qvel[:] = 0.
    sim.data.qacc_warmstart[:] = 0.
    sim.forward()
    env.scene.reset()
    controls = [torch.randn_like(action) * .02 for _ in range(5)]
    manager = env.action_manager

    def buffers():
        values = {name: getattr(sim.data, name)._tensor for name in
                  ('qpos', 'qvel', 'qacc', 'qacc_warmstart', 'ctrl', 'time')}
        for name in ('action', 'prev_action', 'prev_prev_action'):
            values[name] = getattr(manager, name)
        values.update(vars(env.scene['feet_ground_contact']._air_time_state))
        values.update(env.scene['self_collision']._history_state)
        return values

    def snapshot():
        return {name: x.clone() for name, x in buffers().items()}

    def native(u):
        manager.process_action(u)
        for _ in range(env.cfg.decimation):
            manager.apply_action()
            env.scene.write_data_to_sim()
            sim.step()
            env.scene.update(dt=env.physics_dt)

    start = snapshot()
    reference = []
    for u in controls:
        native(u)
        reference.append(snapshot())

    # Compare two native passes as well. Parallel simulation can differ slightly
    # on replay. Enforce exact control, time, action history and sensor bookkeeping.
    tolerances = {'qpos': 1e-5, 'qvel': 1e-4, 'qacc': 1e-2, 'qacc_warmstart': 1e-2}
    for mode in ('native', 'graph'):
        for key, value in buffers().items():
            value.copy_(start[key])
        sim.forward()
        errors = {key: 0. for key in tolerances}
        for i, u in enumerate(controls):
            if mode == 'graph':
                graph.advance(env, u)
            else:
                native(u)
            for key, value in buffers().items():
                expected = reference[i][key]
                if key in errors:
                    errors[key] = max(errors[key], float((value - expected).abs().max()))
                torch.testing.assert_close(value, expected, rtol=0, atol=tolerances.get(key, 0.),
                                           msg=lambda desc: f'{mode} interval {i} {key}: {desc}')
        print(mode, 'max absolute differences', errors)
    print('Matched 5 intervals including action history, air time and contact buffers.')
    env.physics_graph = graph
    for i in range(12):
        if i in (4, 9):
            env.episode_length_buf[:5] = env.max_episode_length - 1
        before = collector.episode_ids.clone()
        count = env._sim_step_counter
        transition = collector.step(torch.randn_like(action) * .1)
        assert env._sim_step_counter == count + env.cfg.decimation
        done = transition.terminated | transition.truncated
        torch.testing.assert_close(collector.episode_ids, before + done.long())
        if i in (4, 9):
            assert transition.truncated[:5].all()
            ids, terminal, metadata = env.terminal_snapshot
            torch.testing.assert_close(pack(transition.next_state)[ids], pack(terminal)[ids])
            for name in metadata:
                torch.testing.assert_close(transition.next_task[name][ids], metadata[name][ids])
            assert (env.episode_length_buf[ids] == 0).all()
    print('Passed two forced timeout batches, episode counters and terminal snapshot checks.')


def main():
    import src.tasks  # register tasks
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    task = 'EngineAI-T800-AMP-Rough'
    cfg, _ = configure_defaults(task, load_env_cfg(task), load_rl_cfg(task))
    apply_encoder_bias_obs_cfg(cfg, True)
    cfg.scene.num_envs = 32
    cfg.seed = 42
    torch.manual_seed(42)
    env = CaptureEnv(cfg=cfg, device='cuda:0')
    try:
        env.learned_task = env.minimal_labels = True
        env.reset(seed=42)
        check(env)
    finally:
        env.close()


if __name__ == '__main__':
    main()
