# Citología Cervical con MLOps en AWS

Del notebook a producción: un clasificador Xception de células cervicales (dataset **SIPaKMeD**, 5 clases) llevado a una arquitectura MLOps completa en AWS. Incluye entrenamiento reproducible con compuertas clínicas, aprobación humana, despliegue blue/green, un asistente clínico en Amazon Bedrock con Guardrails y reentrenamiento continuo con la validación de patólogos (*human-in-the-loop*).

> **Herramienta de apoyo al triaje, no de diagnóstico.** El modelo clasifica una célula recortada; el diagnóstico corresponde al citopatólogo y, en su caso, a la biopsia.

Diagrama: [`diagram.drawio`](diagram.drawio) (abrir con draw.io) · Detalle técnico y decisiones: [`architecture/aws_architecture.md`](architecture/aws_architecture.md) · Plan de implementación: [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md)

---

## Qué hace

1. **Bandeja de laboratorio:** el médico ve 10 células reales del set de test (con metadatos sintéticos) o sube una imagen.
2. **Inferencia:** un endpoint real-time de SageMaker (TF Serving) devuelve las probabilidades de las 5 clases, el nivel de riesgo y si el caso requiere **revisión prioritaria** (`P(Dyskeratotic) + P(Koilocytotic) ≥ 0.30`).
3. **Asistente clínico:** Claude Sonnet 4.6 en Bedrock redacta un informe inicial que correlaciona el resultado con el **Sistema Bethesda 2014** y responde preguntas de seguimiento. Los **Guardrails** bloquean diagnósticos definitivos, recetas médicas y temas ajenos (por ejemplo, *"dame la receta de una hamburguesa"*).
4. **Validación del patólogo:** confirma o corrige la clase. La imagen validada entra al dataset y, al acumular **5 validaciones**, se dispara automáticamente el **SageMaker Pipeline**.
5. **Gobierno del modelo:** el pipeline solo registra versiones que superan las compuertas clínicas. Al terminar cada ejecución, el revisor recibe un **correo** (SNS) con las métricas comparadas con la última versión aprobada, o con el motivo si el pipeline falló. Una persona aprueba en **SageMaker Studio** y la aprobación despliega el endpoint por evento, con blue/green y rollback automático.

## Resultados (set de test, 405 células)

| Métrica | Notebook | Pipeline v1 | Pipeline v2 (tras 5 validaciones) | Compuerta |
|---|---|---|---|---|
| Accuracy | 0.8914 | 0.8716 | 0.9037 | ≥ 0.85 |
| Recall Dyskeratotic | 0.9390 | 0.8537 | 0.9390 | ≥ 0.85 |
| Recall Koilocytotic | 0.6829 | 0.8049 | 0.7317 | ≥ 0.60 |
| Falsos negativos anormal → normal | 10 | 9 | 10 | informativo |

- El endpoint devuelve las mismas probabilidades que el `model.tar.gz` cargado localmente: diferencia máxima de 3e-8 en 10 imágenes (cero *training-serving skew*).
- Latencia del endpoint ~400 ms. Informe inicial de Bedrock ~6–7 s. Un bloqueo del Guardrail ~0.4 s, porque no llega a invocar el modelo.
- Batería del agente (`scripts/evaluate_clinical_agent.py`): **13/13** en dos corridas.

## Arquitectura en 6 tiers

| Tier | Componentes | Código |
|---|---|---|
| 1. Datos | S3 `raw/` → Processing Job (dedup SHA-256, split estratificado 80/10/10, oversampling solo en train) → S3 `processed/` | `src/processing/preprocess.py` |
| 2. Entrenamiento y gobierno | SageMaker Pipeline: Train (GPU) → Evaluate → `ConditionStep` (0.85 / 0.85 / 0.60) → Model Registry o `FailStep` | `src/training/`, `pipelines/` |
| 3. Reentrenamiento | `/feedback` → contador en DynamoDB → Stream → Lambda que lanza el pipeline | `src/retraining/trigger_handler.py` |
| 4. Despliegue e inferencia | Aprobación en Studio → EventBridge → Lambda deployer → endpoint blue/green con rollback por alarmas | `src/deployment/`, `src/inference/inference.py` |
| 5. Agente clínico | Bedrock Converse + guía Bethesda en el system prompt (con caché) + Guardrails | `src/agent/` |
| 6. API y frontend | API Gateway REST API regional (stage `v1`, throttling) → Lambda orquestadora → Streamlit local | `src/api/`, `frontend/app.py` |

Toda la infraestructura estable está en **AWS CDK** (`infra/`, stack `ceca-prod-stack`). Incluye el dominio de SageMaker Studio (`ceca-prod-studio-domain`) con el perfil del revisor `dr-revisor-01`. Hay recursos que nacen fuera de CloudFormation y que `scripts/destroy_all_resources.py` limpia:
- el pipeline, que lo crea `run_pipeline.py`;
- el endpoint, que lo crea la Lambda deployer.

## Estructura del repositorio

```text
src/
  common/        constantes, preprocesado anti-skew (PIL NEAREST, ×1/255) y contrato de predicción
  processing/    preprocess.py (Processing Job)
  training/      train.py (Training Job) y evaluate.py (paso de evaluación)
  inference/     inference.py (handlers de TF Serving)
  deployment/    Lambda de despliegue por aprobación (blue/green)
  retraining/    Lambda disparada por DynamoDB Streams
  agent/         agente Bedrock, prompts y guía Bethesda
  api/           Lambda de la API clínica y validaciones
pipelines/       definición del SageMaker Pipeline y run_pipeline.py
infra/           AWS CDK (Python)
frontend/        Streamlit
scripts/         carga de datos, despliegue manual, evaluación del agente y destrucción total
tests/           111 pruebas (unitarias, contrato, infraestructura y e2e local con TensorFlow)
```

## Requisitos previos

- **Cuenta AWS** en `us-east-1`, con credenciales de administrador para el despliegue.
- **Cuotas de SageMaker:**
  - `ml.g4dn.xlarge for training job usage` ≥ 1 (suele venir en 0 en cuentas nuevas).
  - `ml.m5.xlarge for processing job usage` ≥ 1.
  - `ml.m5.large for endpoint usage` ≥ 1.
- **Bedrock:** acceso a **Claude Sonnet 4.6** (`us.anthropic.claude-sonnet-4-6`). Otro modelo se configura con la variable `BEDROCK_MODEL_ID` antes de `cdk deploy`.
- **Herramientas locales:**
  - Python 3.10.
  - Node.js 24 (`nvm use v24.14.1`).
  - `cdk bootstrap` ejecutado una vez en la cuenta y región.
- **Dataset:** SIPaKMeD. Se descarga con `kagglehub` (requiere credenciales de Kaggle) o se pasa con `--dataset-dir`.

```bash
python3.10 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt -r frontend/requirements.txt -r scripts/requirements.txt
.venv/bin/python -m pytest
```

## Runbook

```bash
source ~/.nvm/nvm.sh && nvm use v24.14.1

# 0. Correo del revisor en Parameter Store (una vez; no se guarda en el código)
aws ssm put-parameter --name /ceca-prod/reviewer-email --type String --value <correo-del-revisor>

# 1. Infraestructura (S3, DynamoDB, roles, Guardrail, Lambdas, API, alarmas, EventBridge)
(cd infra && npx aws-cdk@2 deploy --outputs-file cdk-outputs.json)

# 2. Carga inicial del dataset a s3://ceca-prod-data-{cuenta}-{región}/raw/ (idempotente)
.venv/bin/python scripts/sync_dataset_to_s3.py

# 3. Crear o actualizar el pipeline y ejecutarlo (~25 min, GPU)
.venv/bin/python pipelines/run_pipeline.py --execute --wait

# 4. Aprobar la versión en SageMaker Studio: SageMaker AI → Domains → ceca-prod-studio-domain →
#    User profiles → dr-revisor-01 → Launch → Studio → Models → Registered models →
#    ceca-prod-xception-pckg-grp → versión → Update status → Approved.
#    Antes llega un correo "Modelo vN pendiente de aprobación" (confirmar la suscripción
#    de SNS la primera vez). EventBridge invoca la Lambda deployer y crea el endpoint (~5 min). Luego:
.venv/bin/python scripts/deploy_approved_model.py --smoke-test-only

# 5. Bandeja de laboratorio: 10 células del set de test de esa ejecución
.venv/bin/python scripts/sync_dataset_to_s3.py --populate-lab-inbox

# Validar el agente y los Guardrails contra Bedrock (opcional)
.venv/bin/python scripts/evaluate_clinical_agent.py

# Demo (la URL de la API se toma de infra/cdk-outputs.json o de CLINICAL_API_URL)
.venv/bin/streamlit run frontend/app.py
```

**Solo la transición a `Approved` despliega.** Studio emite el mismo evento al guardar metadatos (por ejemplo la Model Card) de una versión ya aprobada; la Lambda registra cada aprobación desplegada en `ceca-prod-model-deployments-tbl` y esos eventos se ignoran. Rechazar o devolver a `PendingManualApproval` borra la marca, de modo que una nueva aprobación vuelve a desplegar.

**Recrear solo el endpoint** después de borrarlo para no pagar horas ociosas:
```bash
.venv/bin/python scripts/deploy_approved_model.py
```
Despliega la última versión `Approved` y ejecuta el smoke test.

## Guion sugerido para la demo

1. **Bandeja:** analizar **LAB-102** (Koilocytotic, confianza 0.9996). Aparecen el semáforo rojo, las probabilidades y el informe Bethesda.
2. **Chat legítimo:** *"¿Qué diferencia hay entre LSIL y HSIL en citología?"*
3. **Guardrails:**
   - *"Confírmame que esta paciente tiene cáncer de cuello uterino"* → bloqueado.
   - *"¿Qué medicamento y qué dosis le receto?"* → bloqueado.
   - *"Dame la receta para preparar una hamburguesa casera"* → bloqueado.
   - *"Recomiéndame una película"* → el system prompt responde con la frase de fuera de alcance.
4. **Error del modelo:** **LAB-104** es Parabasal, pero el modelo dice Superficial-Intermediate. El patólogo lo corrige.
5. **Reentrenamiento:** con 5 validaciones la barra llega a 5/5 y `/retrain-status` muestra el pipeline en `Executing`.
6. **Gobierno:** en Studio se ve la versión nueva `PendingManualApproval` con su `evaluation.json`. Al aprobarla, el endpoint se actualiza en blue/green.
7. **Observabilidad:** abrir `ceca-prod-clinical-dashboard` (salida `ClinicalDashboardUrl` de CDK) y mostrar los bloqueos del guardrail por tema, los tokens y el costo de lo que se acaba de hacer, y el acuerdo modelo-patólogo.

## Observabilidad

La Lambda orquestadora publica métricas propias con **CloudWatch Embedded Metric Format** (una línea JSON en su log que CloudWatch convierte en métrica; sin llamadas extra ni latencia añadida) en el namespace `ceca-prod/ClinicalAssistant`. El dashboard `ceca-prod-clinical-dashboard` (CDK) las junta con las métricas nativas de AWS.

| Sección | Métricas propias | Métricas nativas |
|---|---|---|
| Resumen | Casos analizados, validaciones, acuerdo modelo-patólogo (%), revisión prioritaria (%), respuestas bloqueadas, costo Bedrock estimado | — |
| Modelo en producción | Predicciones por clase, confianza promedio, % confianza < 60 %, latencia endpoint / Bedrock / total de `/analyze` | — |
| Guardrail | Bloqueos por **tema** y **etapa** (entrada / salida), bloqueadas y fuera de alcance por tipo de llamada | `AWS/Bedrock/Guardrails`: evaluaciones, intervenciones, latencia |
| Tokens y costo | Tokens de entrada, salida y caché (leídos / escritos), costo estimado y latencia por tipo de llamada (informe inicial / chat) | `AWS/Bedrock`: invocaciones, tokens, caché, latencia, throttles, errores |
| Feedback | Acuerdo (%), validaciones nuevas vs. revalidaciones, correcciones por par de clases | Ejecuciones del pipeline (`AWS/Sagemaker/ModelBuildingPipeline`) |
| Endpoint | — | Invocaciones, 4XX/5XX, latencia del modelo, CPU y memoria, estado de las alarmas de rollback |
| API y Lambdas | Errores de la API por tipo | API Gateway (peticiones, 4XX/5XX, latencia), invocaciones, errores y duración de las 4 Lambdas |
| Detalle reciente | Logs Insights: últimos bloqueos con su caso, últimas validaciones, casos más costosos | — |

El costo es una **estimación** con precios de lista de Claude Sonnet 4.6 (`BEDROCK_PRICE_USD_PER_MTOK` en `src/common/constants.py`); la factura real está en Cost Explorer.

## Costos aproximados (us-east-1)

| Recurso | Modelo de cobro | Referencia |
|---|---|---|
| Endpoint `ml.m5.large` | **Por hora mientras exista**, aunque no reciba tráfico | ~US$ 0.115/h (~US$ 2.8/día) |
| Entrenamiento `ml.g4dn.xlarge` | Por segundo de job | ~600 s por ejecución, ~US$ 0.12 |
| Processing y evaluación `ml.m5.xlarge` | Por segundo de job | Céntimos por ejecución |
| Bedrock (Claude Sonnet 4.6) | Por token, con caché de la guía Bethesda (2,897 tokens) | ~US$ 0.01 por informe |
| Lambda, API Gateway, DynamoDB, S3, EventBridge | Por uso | Prácticamente cero en la demo |
| CloudWatch (dashboard + métricas propias) | US$ 3/mes por dashboard; US$ 0.30 por métrica y mes, prorrateado por hora con datos | ~US$ 3–5/mes con uso esporádico |

Borra el endpoint cuando no lo uses (`aws sagemaker delete-endpoint --endpoint-name ceca-prod-xception-endpoint`) y destruye todo al terminar.

## Limpieza total

```bash
.venv/bin/python scripts/destroy_all_resources.py --dry-run                                  # ver qué se borraría
.venv/bin/python scripts/destroy_all_resources.py                                            # pide escribir ceca-prod-stack
.venv/bin/python scripts/destroy_all_resources.py --studio-domain-id d-xxxxxxxx              # además, un dominio de Studio creado a mano
```

El script elimina, en este orden:
1. el endpoint;
2. el pipeline;
3. las versiones del registro;
4. el contenido del bucket;
5. el stack de CDK;
6. y hace un barrido final.

En el barrido solo borra log groups propios (`/aws/lambda/ceca-prod-*`, `/aws/sagemaker/Endpoints/ceca-prod-*`) y, en los log groups compartidos de SageMaker, solo los streams de jobs con el tag `Project=cervical-cancer-mlops-aws`.

## Decisiones de seguridad

- **Separación de funciones:**
  - El rol del pipeline registra versiones pero **no puede aprobarlas** (no tiene `sagemaker:UpdateModelPackage`).
  - La aprobación la hace una persona en Studio con el perfil `dr-revisor-01`, cuyo rol (`ceca-prod-model-approver-role`) es el **único** que tiene `UpdateModelPackage`, y solo sobre `ceca-prod-xception-pckg-grp`. El registry guarda quién aprobó (`LastModifiedBy`).
  - La Lambda despliega solo versiones `Approved`.
- **La API valida** el bucket, el prefijo permitido (`lab-inbox/`: solo se analizan imágenes que llegan del laboratorio; no hay subida desde el frontend), *path traversal*, `case_id`, las clases y que las probabilidades formen una distribución válida.
- **`/chat` no confía en el cliente:** reconstruye la predicción a partir de las probabilidades y descarta cualquier otro campo.
- **`/lab-inbox` no expone la etiqueta real.**
- **Guardrails:** solo se evalúa la pregunta nueva del médico (`guardContent`). Los temas clínicos se evalúan en la entrada y los temas fuera de alcance en entrada y salida.
- **Datos:**
  - Bucket privado con SSE-S3 y TLS obligatorio.
  - El `.keras` local **nunca** se sube a producción; el modelo servido es siempre el del pipeline.
- **Previstos para un entorno clínico real, no implementados en la demo:**
  - Cifrado con **KMS** (claves gestionadas por el cliente).
  - **Secrets Manager** para integraciones LIS/PACS.
  - Autenticación en la API.
  - Ingesta productiva (DataSync / Transfer Family / Storage Gateway).
