# LLM on EKS: Surviving an AZ Failure with ARC Zonal Shift

Hi there! 👋🏽 In the previous posts, the stack serves, scales and fine-tunes `Qwen2.5-1.5B-Instruct` on EKS. Before production, a teammate asked: "what if one Availability Zone breaks, when a new GPU replica takes ~8 minutes to serve traffic?"

So in this post, we'll test Amazon Application Recovery Controller (ARC) zonal shift on this stack, and look at where static stability and GPU cost savings pull in opposite directions.

## TL;DR

<!-- TODO: from a real zonal shift run -->

## What Changed from the Previous Post

- **EKS zonal shift on.** `eks.Cluster` has no prop for it, so an `AwsCustomResource` calls `UpdateClusterConfig` with `zonalShiftConfig.enabled=true`.
- **One NAT Gateway per AZ.** With one NAT, losing its AZ cuts egress (S3 sync, pip installs) for the AZ we shift traffic to.
- **One warm vLLM replica per AZ.** `min_replicas: 2` plus a zone `topologySpreadConstraint` on the GPU workers, so the healthy AZ already serves when the shift starts.
- **`just` recipes** to start, inspect and cancel a zonal shift.
- **The chat UI runs in the cluster.** `chat-stack` deploys the Gradio app (`src/chat_gradio`) from a ConfigMap, and it calls vLLM through `vllm-serve-svc`. Through `kubectl port-forward` to vLLM, a laptop would pin one pod and skip the Service that zonal shift steers. Open it with `just chat-ui`.

<!-- TODO: architecture diagram, 2 AZs -->

## Static Stability vs Scale to Zero

<!-- TODO: scale_llm scaled GPUs to zero; surviving an AZ means paying for a warm GPU per AZ, 24/7. Cost of 2 x g4dn.xlarge vs the ~8 min to bring a replica up -->

## What Zonal Shift Moves (and What It Doesn't)

<!-- TODO: EndpointSlices drop the AZ's endpoints, managed node groups stop launching there; Karpenter-launched GPU nodes, the Ray head (single point of failure, GCS fault tolerance would need external Redis), RDS single-AZ for KFP -->

## Running the Test

First, find the AZ to shift away from:

```bash
$ just zones
# runs:
# aws ec2 describe-availability-zones --query 'AvailabilityZones[].[ZoneName,ZoneId]' --output text
# kubectl get nodes -L topology.kubernetes.io/zone,role,workload
```

Zonal shift takes an AZ ID (`use1-az1`), not an AZ name (`us-east-1a`). AWS maps names to physical zones per account, so `us-east-1a` in two accounts can be two different data centers, while the ID is the same everywhere. The first command prints the name to ID mapping. The second lists the nodes with their zone label, so we can pick the AZ that holds a GPU worker.

Then put steady load on the Service that zonal shift steers:

```bash
$ just locust
# runs: kubectl apply -f manifests/locust-pod.yaml, then a port-forward to the Locust UI on localhost:8089
```

Locust runs in a pod in the cluster and sends requests to `vllm-serve-svc`, the same way the chat UI does. Load from a laptop through `kubectl port-forward` would pin one pod and skip the Service, so it would not see the shift.

Start the shift:

```bash
$ just zonal-shift-start use1-az1 30m
# runs:
# aws arc-zonal-shift start-zonal-shift --away-from use1-az1 --expires-in 30m \
#   --resource-identifier <cluster ARN> --comment "survive_llm test"
```

`--resource-identifier` is the EKS cluster ARN (the recipe gets it with `aws eks describe-cluster`). The cluster is the resource ARC shifts, which works because `eks-stack` turned zonal shift on for it. `--expires-in` makes the shift end by itself, so a forgotten test does not keep an AZ out for days. The response has a `zonalShiftId`.

Watch it, and end it early when the test is done:

```bash
$ just zonal-shift-status
# runs: aws arc-zonal-shift get-managed-resource --resource-identifier <cluster ARN>

$ just zonal-shift-cancel <zonal-shift-id>
# runs: aws arc-zonal-shift cancel-zonal-shift --zonal-shift-id <zonal-shift-id>
```

`get-managed-resource` lists the active shifts and `appliedWeights`, the share of traffic each AZ gets. During the shift the shifted AZ shows `0`. `cancel-zonal-shift` brings the weights back without waiting for `--expires-in`.

<!-- TODO: errors and latency during the shift, from Locust -->

## Results

<!-- TODO -->

## Deploy

<!-- TODO: same as the previous post; check the G/VT vCPU quota covers 4 x g4dn.xlarge (2 warm + 2 during a blue/green upgrade) -->

## Conclusion

<!-- TODO -->
