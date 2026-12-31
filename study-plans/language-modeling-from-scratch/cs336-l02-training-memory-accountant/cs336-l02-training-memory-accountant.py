def memory_accountant(
    param_shapes: list[list[int]], param_bytes_per_element: int,
    grad_bytes_per_element: int, activation_shapes: list[list[int]],
    activation_bytes_per_element: int, optimizer: str,
    optimizer_bytes_per_element: int,
) -> dict:
    """
    Returns integer byte counts for parameters, gradients, activations, optimizer_state, and total.
    """
    param_elements = 0
    if len(param_shapes) == 0:
            param_elements = 0
    else : 
        for lis in param_shapes:
            r = 0
            prod = 1
            while r < len(lis):
                prod *= lis[r]
                r += 1

            param_elements += prod
            
    act_elements = 0
    if len(activation_shapes) == 0:
            act_elements = 0
    else:
        for lis in activation_shapes:
            r = 0
            prod = 1
            while r < len(lis):
                prod = prod * lis[r]
                r += 1

            act_elements += prod

    parameters = param_elements * param_bytes_per_element
    gradients = param_elements * grad_bytes_per_element
    activations = act_elements * activation_bytes_per_element
    optimizer_state_multiplier = {
    "adam": 2,
    "sgd": 0,
    "adagrad": 1,
}
    optimizer_state = param_elements * optimizer_bytes_per_element * optimizer_state_multiplier[optimizer]
    total = parameters + gradients + activations + optimizer_state
    return {"parameters":parameters,"gradients":gradients,"activations":activations,"optimizer_state":optimizer_state,"total":total}