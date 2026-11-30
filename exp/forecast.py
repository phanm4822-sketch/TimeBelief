import torch


class CudaGraphForecast:
    """Capture full forecast batches for CUDA replay."""

    def __init__(self, model, batch_size, autocast_dtype=None):
        self.model = model
        self.batch_size = batch_size
        self.autocast_dtype = autocast_dtype
        self.graph = None

    @staticmethod
    def _layout(tensor):
        return tensor.shape, tensor.stride(), tensor.dtype, tensor.device

    def _capture(self, horizon, inputs):
        self.signature = horizon, tuple(self._layout(tensor) for tensor in inputs)
        self.static = tuple(torch.empty_strided(
            tensor.shape, tensor.stride(), dtype=tensor.dtype, device=tensor.device)
            for tensor in inputs)
        for buffer, tensor in zip(self.static, inputs, strict=True):
            buffer.copy_(tensor)
        self.constants = self.model.prepare_graph_constants(self.static[0], horizon)
        stream = torch.cuda.Stream(device=inputs[0].device)
        current = torch.cuda.current_stream(inputs[0].device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.model(self.static[0], horizon, *self.static[1:], graph_constants=self.constants)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.output = self.model(
                    self.static[0], horizon, *self.static[1:], graph_constants=self.constants)
        current.wait_stream(stream)
        self.graph = graph

    def __call__(self, history, *, horizon, x_mark=None, future_mark=None):
        autocast_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
        if (self.model.training or torch.is_grad_enabled() or history.device.type != "cuda"
                or history.dtype != torch.float32 or autocast_dtype != self.autocast_dtype):
            raise ValueError("CUDA Graph replay requires frozen CUDA inference at its captured precision")
        if history.size(0) != self.batch_size:
            return self.model(history, horizon, x_mark, future_mark)

        inputs = (history, x_mark, future_mark) if self.model.use_calendar else (history,)
        layout = horizon, tuple(self._layout(tensor) for tensor in inputs)
        if self.graph is None:
            self._capture(horizon, inputs)
        elif layout != self.signature:
            return self.model(history, horizon, x_mark, future_mark)
        else:
            for buffer, tensor in zip(self.static, inputs, strict=True):
                buffer.copy_(tensor)

        self.graph.replay()
        # Replay reuses the output buffer.
        return self.output


class CompiledForecast:
    """Compile the forecast chunks used by full evaluation batches."""

    def __init__(self, model, batch_size):
        self.model = model
        self.batch_size = batch_size
        self.predict_chunk = torch.compile(model._predict_chunk, fullgraph=True, dynamic=False)

    def __call__(self, history, *, horizon, x_mark=None, future_mark=None):
        if history.size(0) != self.batch_size:
            return self.model(history, horizon, x_mark, future_mark)
        if (self.model.training or torch.is_grad_enabled() or history.device.type != "cuda"
                or not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.float16):
            raise ValueError("Compiled evaluation requires CUDA with FP16 autocast")
        return self.model(history, horizon, x_mark, future_mark, predict_chunk=self.predict_chunk)
