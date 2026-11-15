import os

from aws_cdk import Stack, CfnOutput, aws_eks as eks
from constructs import Construct


CHART_ENV = {
    "rayVersion": "RAY_VERSION",
    "vllmVersion": "VLLM_VERSION",
    "awsCliImage": "AWS_CLI_IMAGE",
    "maxReplicas": "VLLM_MAX_REPLICAS",
    "servedModelName": "SERVED_MODEL_NAME",
    "dtype": "DTYPE",
    "quantization": "QUANTIZATION",
    "maxModelLen": "MAX_MODEL_LEN",
}

RAYSERVICE_HEALTH = """
hs = {}
local pending = obj.status and obj.status.pendingServiceStatus and obj.status.pendingServiceStatus.rayClusterName
if pending ~= nil and pending ~= "" then
  hs.status = "Progressing"
  hs.message = "new RayCluster " .. pending .. " is coming up"
elseif obj.status and obj.status.serviceStatus == "Running" then
  hs.status = "Healthy"
  hs.message = "serving"
else
  hs.status = "Progressing"
  hs.message = "waiting for the Serve app"
end
return hs
"""

"""Discord webhook template for Argo notifications."""
DISCORD_TEMPLATE = """
webhook:
  discord:
    method: POST
    body: |
      {{"content": "{text}"}}
"""
NOTIFICATIONS = {
    "notifiers": {
        "service.webhook.discord": "url: $discord-url\nheaders:\n- name: Content-Type\n  value: application/json\n",
    },
    "templates": {
        "template.app-synced": DISCORD_TEMPLATE.format(
            text="[synced] {{.app.metadata.name}} synced to {{.app.status.sync.revision}}"),
        "template.app-healthy": DISCORD_TEMPLATE.format(
            text="[healthy] {{.app.metadata.name}} is healthy: {{.app.status.health.message}}"),
        "template.app-out-of-sync": DISCORD_TEMPLATE.format(
            text="[out of sync] {{.app.metadata.name}} is out of sync with Git"),
    },
    "triggers": {
        "trigger.on-synced": "- when: app.status.operationState != nil and app.status.operationState.phase in ['Succeeded']\n"
                             "  oncePer: app.status.operationState.syncResult.revision\n  send: [app-synced]\n",
        "trigger.on-healthy": "- when: app.status.health.status == 'Healthy'\n  send: [app-healthy]\n",
        "trigger.on-out-of-sync": "- when: app.status.sync.status == 'OutOfSync'\n  send: [app-out-of-sync]\n",
    },
}


class ArgocdStack(Stack):

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        cluster: eks.Cluster,
        repo_url: str,
        revision: str,
        model_bucket_name: str,
        script_sha: str,
        prerequisites: list,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        argocd = cluster.add_helm_chart(
            "ArgoCD",
            chart="argo-cd",
            repository="https://argoproj.github.io/argo-helm",
            version="10.9.6",
            release="argocd",
            namespace="argocd",
            create_namespace=True,
            values={
                "global": {"nodeSelector": {"role": "system"}},
                "dex": {"enabled": False},
                "notifications": NOTIFICATIONS,
                "configs": {
                    "params": {"server.insecure": True},
                    # poll Git every 30s (default 120s + 60s jitter)
                    "cm": {
                        "timeout.reconciliation": "30s",
                        "timeout.reconciliation.jitter": "0s",
                        "resource.customizations.health.ray.io_RayService": RAYSERVICE_HEALTH,
                    },
                },
            },
        )

        # the model version comes from Git commit, s3 bucket, region and script hash from CDK
        app = cluster.add_manifest(
            "VllmApplication",
            {
                "apiVersion": "argoproj.io/v1alpha1",
                "kind": "Application",
                "metadata": {
                    "name": "vllm",
                    "namespace": "argocd",
                    "finalizers": ["resources-finalizer.argocd.argoproj.io"],
                    "annotations": {
                        f"notifications.argoproj.io/subscribe.{t}.discord": ""
                        for t in ("on-synced", "on-healthy", "on-out-of-sync")
                    },
                },
                "spec": {
                    "project": "default",
                    "source": {
                        "repoURL": repo_url,
                        "targetRevision": revision,
                        "path": "hypertuning_llm/manifests/vllm",
                        "helm": {
                            "parameters": [
                                {"name": "modelBucket", "value": model_bucket_name},
                                {"name": "region", "value": self.region},
                                {"name": "scriptSha", "value": script_sha},
                                *({"name": k, "value": os.environ[v]} for k, v in CHART_ENV.items()),
                            ],
                        },
                    },
                    "destination": {"server": "https://kubernetes.default.svc", "namespace": "kuberay"},
                    "syncPolicy": {"automated": {"prune": True, "selfHeal": True}},
                },
            },
        )
        app.node.add_dependency(argocd)
        for p in prerequisites:
            app.node.add_dependency(p)

        CfnOutput(
            self, "ArgocdNote",
            value="UI: just argocd-ui (localhost:8081, user admin). Password: just argocd-password",
            description="How to reach Argo CD after deployment",
        )
