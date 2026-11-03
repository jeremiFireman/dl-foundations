from micrograd import Value
import torch


def test_expression():
    vals = {"a": 0.5, "b": -1.5, "c": 1.0, "d": 0.8}

    # micrograd
    m = {k: Value(v) for k, v in vals.items()}
    m_out = ((m["a"]*m["b"] + m["c"]) * m["d"] + m["a"]).tanh()       # ((a*b + c) * d + a).tanh
    m_out.backward()
    
    # pytorch               
    t = {k: torch.tensor(v, dtype=torch.double, requires_grad=True) for k,v in vals.items()}
    t_out =  ((t["a"]*t["b"] + t["c"]) * t["d"] + t["a"]).tanh()       # ((a*b + c) * d + a).tanh
    t_out.backward()

    # matching output values
    assert abs(m_out.data - t_out.item()) < 1e-6

    # matching gradients
    for k in vals:
        m_grad, t_grad = m[k].grad, t[k].grad.item()
        print(f"{k}: micrograd={m_grad:.6f} torch={t_grad:.6f}")
        assert abs(m_grad - t_grad) < 1e-6, f"gradients diff for {k}"

if __name__ == "__main__":
    test_expression()
    print("All Tests Passed")

