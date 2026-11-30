from train_wta import *



def train_wta_in_pmd(
        seed,
        fn_target_data,
        batch_size=32,
        lr_lateral=1e+1,
        lr_self=1e-3,
        lambda_fr_reg=1e-6,
        num_epochs=3,
        test_freq=20,
        train_with_adjoint=True,
        train_with_noise=True,
        device=torch.device("cpu")):
    """
    Train a BrainNetwork of two agranular PMd columns to perform winner-take-all decision-making.
    """
    set_seed(seed)

    # Build network
    config = config_path('pmd_wta_params.toml')
    general_config = config_path('general_params_agranular.toml')
    network = build_wta_network('pmd', config, general_config)


    # Prepare train and test data, and optimizer
    train_loader, test_states, test_stims = get_data(fn_target_data, batch_size,
                                                     network.params['model']['time_params'],
                                                     seed, scale_down=40.0)
    test_states = test_states.to(device)
    optimizer = torch.optim.RMSprop([{'params': network.connections[f'lateral_pmd_pmd'].weights, 'lr': lr_lateral},
                                     {'params': network.connections[f'self_excitation_pmd_pmd'].weights, 'lr': lr_self}])


    # Train the network
    wta_training_loop(network,
                      optimizer,
                      train_loader,
                      test_stims,
                      test_states,
                      lambda_fr_reg,
                      num_epochs,
                      test_freq,
                      train_with_adjoint,
                      train_with_noise,
                      area='pmd',
                      seed=seed,
                      device=device)



if __name__ == '__main__':

    fn_target_data = data_path('ds_wta.pt')

    for seed in range(1, 11):
        print('Seed:', seed)
        train_wta_in_pmd(seed, fn_target_data, train_with_adjoint=False, train_with_noise=True)
