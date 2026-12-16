# Two isolated workspaces. The shared app requires a Secret Manager gate at startup.
param(
    [Parameter(Mandatory=$true)][string]$Project,
    [Parameter(Mandatory=$true)][ValidatePattern('^sha256:[a-f0-9]{64}$')][string]$Digest,
    [string]$Region = 'us-central1',
    [ValidatePattern('^[1-9][0-9]*$')][string]$OpenAISecretVersion,
    [switch]$Shared,
    [switch]$OpenLogin,
    [ValidateSet(4,6,8)][int]$WorkerCpu = 4,
    [ValidateRange(1,12)][int]$ReviewWorkers = 8
)
$ErrorActionPreference = "Stop"
$service = 'readily'
$bucket = "$Project-reviews"
$mode = 'private'
$modelSettings = 'READILY_AI_LIMIT=16,READILY_AI_TOTAL=16'
$access = @('--no-allow-unauthenticated')
if ($Shared) {
    $service = 'readily-shared'
    $bucket = "$Project-shared-reviews"
    $mode = 'shared'
    $modelSettings = 'READILY_AI_UNCAPPED=1'
    $access = @('--no-allow-unauthenticated','--set-secrets=READILY_GATE=readily-shared-gate:latest')
}
if ($OpenLogin -and !$Shared) {throw 'Only the password-gated deployment can expose a login page.'}
$worker = "$service-worker@$Project.iam.gserviceaccount.com"
$web = "$service-web@$Project.iam.gserviceaccount.com"
$image = "$Region-docker.pkg.dev/$Project/readily/app@$Digest"
$envs = "GOOGLE_CLOUD_PROJECT=$Project,READILY_BUCKET=$bucket,READILY_DATABASE=$service,READILY_ACCESS=$mode,$modelSettings"
$job = "projects/$Project/locations/$Region/jobs/$service-worker"
$workerSecrets = @('--clear-secrets')
if ($OpenAISecretVersion) {
    # Only the processing job receives the pinned credential. The API exposes availability.
    $envs += ',READILY_OPENAI=1'
    $workerSecrets = @("--set-secrets=OPENAI_API_KEY=OPENAI_API_KEY:$OpenAISecretVersion")
}
gcloud.cmd run jobs deploy "$service-worker" --image=$image --region=$Region --project=$Project --service-account=$worker `
    --set-env-vars="$envs,READILY_REVIEW_WORKERS=$ReviewWorkers" --command=python --args="-m,readily.cloud_worker" --cpu=$WorkerCpu --memory=8Gi `
    --tasks=1 --max-retries=0 --task-timeout=4h @workerSecrets --quiet
if ($LASTEXITCODE) { throw 'Job release failed' }
gcloud.cmd run jobs add-iam-policy-binding "$service-worker" --region=$Region --project=$Project `
    --role=roles/run.jobsExecutorWithOverrides --member="serviceAccount:$web" --quiet --format="value(version)"
if ($LASTEXITCODE) { throw 'Job invocation IAM failed' }
gcloud.cmd run deploy $service --image=$image --region=$Region --project=$Project --service-account=$web `
    --set-env-vars="$envs,READILY_JOB=$job,READILY_PROXY_PORT=8060" --cpu=1 --memory=2Gi `
    --min=0 --max=3 --timeout=900 --concurrency=12 @access --quiet
if ($LASTEXITCODE) { throw 'Service release failed' }
if ($Shared -and $OpenLogin) {
    gcloud.cmd run services add-iam-policy-binding readily-shared --project=$Project --region=$Region `
      --member=allUsers --role=roles/run.invoker --quiet
    if ($LASTEXITCODE) { throw 'Shared login is still private.' }
}
