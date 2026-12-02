{{- define "ai-stack.labels" -}}
app.kubernetes.io/part-of: ai-stack
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
{{- end -}}
