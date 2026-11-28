# Arquitectura en AWS: decisiones, flujos y lecciones de la implementación

Este documento complementa el [`README.md`](../README.md) y el diagrama [`diagram.drawio`](../diagram.drawio). Recoge **por qué** la arquitectura es como es y qué se aprendió al ejecutarla de verdad en la cuenta `055068999919` (`us-east-1`).

---

## 1. Flujos principales

### 1.1 Entrenamiento gobernado

```text
raw/ ──► Processing (SKLearn 1.2-1) ──► processed/<exec_id>/{train,validation,test,summary}
                                              │
             ┌────────────────────────────────┤
             ▼                                ▼
   Training (TF 2.14.1 GPU)        Evaluation (TF 2.14.1 CPU) ◄── models/<job>/model.tar.gz
   model.tar.gz = 1/ + code/          evaluation.json (PropertyFile)
                                              │
                                     ConditionStep (ParameterFloat)
                          Accuracy ≥ 0.85 · Dyskeratotic recall ≥ 0.85 · Koilocytotic recall ≥ 0.60
                                 │ pasa                           │ no pasa
                                 ▼                                ▼
               RegisterModel (PendingManualApproval,      FailStep con las métricas
               ModelMetrics = evaluation.json)            obtenidas en el mensaje
```

- **Anti-leakage:**
  - Deduplicación por SHA-256 antes del split (si hay duplicados se queda el `feedback_*`).
  - Split estratificado 80/10/10 con `SEED=42`.
  - `RandomOverSampler` **solo** en train.
  - `split_summary.json` registra `leakage_check_passed`.
- **Reproducibilidad con el notebook:** el split es idéntico fila por fila, tanto con sklearn 1.4.2 (notebook) como con 1.2.1 (contenedor). Tiene 3239/405/405 imágenes, que pasan a 3325 en train tras el oversampling.
- **Checkpoint:** el SavedModel `1/` se exporta desde el mejor `val_loss`, no desde la última época. En Keras 2, `restore_best_weights` solo restaura si el EarlyStopping se activa.

### 1.2 Inferencia sin skew

- **Mismo preprocesado en los tres lugares:** el entrenamiento (`flow_from_dataframe(interpolation="nearest")`), la evaluación y el endpoint (`inference.py → common/image_ops.py`) hacen redimensionado PIL **NEAREST** y multiplican por `float32(1/255)`.
- **Verificación:**
  - Un test compara bit a bit con Keras sobre imágenes reales de SIPaKMeD, con un control negativo bicúbico.
  - En la nube, el endpoint frente al `model.tar.gz` local difieren como máximo 3e-8.
- **Contrato JSON:** lo genera `common/prediction.py` e incluye:
  - `predicted_class`, `confidence` y `probabilities` (5 clases);
  - `risk_level`;
  - `abnormal_probability`;
  - `requires_priority_review` (`P(Dysk) + P(Koilo) ≥ 0.30`).

### 1.3 Aprobación y despliegue

```text
Revisor en SageMaker Studio ──► ModelPackage = Approved
        ──► EventBridge (SageMaker Model Package State Change, grupo ceca-prod-xception-pckg-grp)
        ──► ceca-prod-model-deployer-fn
              ├─ relee el ModelPackage (si lo revocaron, no despliega y borra la marca)
              ├─ ¿aprobación ya desplegada en ceca-prod-model-deployments-tbl? → skipped (evento de metadatos)
              ├─ crea ceca-prod-xception-model-v<N> y ceca-prod-xception-epc-v<N> (idempotente)
              ├─ endpoint inexistente → CreateEndpoint
              ├─ endpoint en servicio → UpdateEndpoint blue/green (ALL_AT_ONCE, 5 min de bake)
              │      rollback automático con ceca-prod-xception-5xx-alarm y ceca-prod-xception-latency-alarm
              ├─ endpoint ocupado → error, y EventBridge reintenta (sin marca)
              └─ éxito → escribe la marca (versión, fecha, acción, aprobador)
```

Medido: la Lambda creó el endpoint **3 s** después de la aprobación, y el endpoint quedó `InService` en ~3 min.

### 1.3.1 Aviso al revisor

```text
Ejecución del pipeline termina (Succeeded / Failed)
        ──► EventBridge ceca-prod-pipeline-status-rule (solo este pipeline)
        ──► ceca-prod-model-notifier-fn
              ├─ Succeeded: lee el paso RegisterModel → versión N, evaluation.json, umbrales de la ejecución
              │             y la última versión Approved → correo "Modelo vN pendiente de aprobación"
              └─ Failed: pasos fallidos y motivo → "Modelo rechazado por compuertas clínicas" o "Pipeline fallido"
        ──► SNS ceca-prod-model-review-topic ──► correo del revisor (/ceca-prod/reviewer-email en Parameter Store)
```

Se usa el evento del **pipeline** y no el del Model Package: llega una sola vez por ejecución (los cambios de metadatos en Studio no generan avisos repetidos) y también cubre los fallos.

### 1.4 Asistente clínico

- **System prompt:** las reglas más `bethesda_guidelines.md` y un `cachePoint`. Son 2,897 tokens cacheados, leídos de caché desde la segunda llamada.
- **Converse:**
  - `maxTokens = 1024`.
  - Thinking desactivado explícitamente.
  - `guardrailConfig` con `trace` habilitado.
- **Qué evalúa el guardrail (`guardContent`):**
  - En el informe inicial, solo la instrucción fija.
  - En el chat, **solo la pregunta nueva**.
  - El JSON del caso y el historial van como texto normal.
- **Historial:** se descartan los pares de turnos bloqueados, y `ground_truth` nunca llega al modelo.

### 1.5 Reentrenamiento por validación humana

```text
POST /feedback ──► copia a raw/im_<clase>/im_<clase>/CROPPED/feedback_<case_id>.<ext>
               ──► DynamoDB: ADD validated_images_count 1 (solo si el caso es nuevo)
DynamoDB Stream (filtro: MODIFY del registro feedback_image_counter)
               ──► ceca-prod-retrain-trigger-fn
                     ├─ count < umbral → skipped
                     ├─ pipeline en ejecución → skipped
                     └─ StartPipelineExecution (ClientRequestToken = eventID)
                        + resta condicional del umbral (sin perder incrementos concurrentes)
```

Medido: la quinta validación lanzó **una** ejecución, el contador volvió a 0 y la invocación del reinicio terminó en `skipped`. Esa ejecución registró la versión 2.

### 1.6 Observabilidad

```
Lambda orquestadora ──(print de una línea EMF por evento)──► CloudWatch Logs
                                                               └─► métricas ceca-prod/ClinicalAssistant
                                                                      └─► ceca-prod-clinical-dashboard
                                                                          (+ AWS/Bedrock, AWS/Bedrock/Guardrails,
                                                                             AWS/SageMaker, AWS/ApiGateway, AWS/Lambda,
                                                                             AWS/Sagemaker/ModelBuildingPipeline)
```

- **EMF en vez de `PutMetricData`:** no necesita permisos IAM extra, no añade latencia ni llamadas a la ruta crítica y cada línea queda también en Logs Insights con el `CaseId` (propiedad, no dimensión, para no multiplicar métricas).
- **Dimensiones acotadas:** `TipoLlamada` (InformeInicial / Chat), `ClasePredicha` (5), `Tema` × `Etapa` del guardrail, `Correccion` (par predicha → validada) y `TipoError`. Las de valores abiertos se grafican con `SEARCH`, así un tema nuevo del guardrail aparece sin tocar el dashboard.
- **Etapa del bloqueo:** se deduce del *trace* del guardrail (`inputAssessment` vs `outputAssessments`); si no hay tema, se registra `OtraPolitica`.
- **Acuerdo modelo-patólogo:** `Acuerdo` vale 100 o 0 por validación; su promedio es la exactitud medida por humanos en producción, la métrica más honesta del sistema.

---

## 2. IAM: mínimo privilegio y separación de funciones

| Rol | Puede | No puede |
|---|---|---|
| `ceca-prod-sagemaker-exec-role` (pipeline y endpoint) | Leer y escribir el bucket del proyecto, crear jobs, registrar versiones (`CreateModelPackage`), `CreateModelPackageGroup` limitado al grupo, descargar de ECR, escribir logs `/aws/sagemaker/*` | **Aprobar modelos** (sin `UpdateModelPackage`) |
| `ceca-prod-model-deployer-role` | `DescribeModelPackage` del grupo, crear y actualizar `ceca-prod-xception-endpoint` / `-epc-*` / `-model-*`, `PassRole` del rol de SageMaker, leer las 2 alarmas | Entrenar, aprobar, tocar otros endpoints |
| `ceca-prod-model-notifier-role` | Leer pasos, parámetros y estado de ejecuciones del pipeline, `DescribeModelPackage` del grupo, `ListModelPackages`, leer `evaluation/`, `Publish` en `ceca-prod-model-review-topic` | Aprobar, desplegar, escribir en S3 |
| `ceca-prod-retrain-trigger-role` | `StartPipelineExecution` y `ListPipelineExecutions` del pipeline, `UpdateItem` del contador | Cualquier otra acción |
| `ceca-prod-clinical-api-role` | Leer `lab-inbox/`, escribir solo `raw/im_*/CROPPED/feedback_*`, `GetItem`/`UpdateItem` del contador, invocar **solo** `ceca-prod-xception-endpoint`, `InvokeModel` **solo** del perfil y el foundation model configurados, `ApplyGuardrail` del guardrail | Escribir en `lab-inbox/`, leer el resto de `raw/` o `processed/`, invocar otros modelos |
| `ceca-prod-model-approver-role` (perfil `dr-revisor-01` en `ceca-prod-studio-domain`) | `AmazonSageMakerReadOnly`, leer `evaluation/`, **`UpdateModelPackage` solo sobre `ceca-prod-xception-pckg-grp`** (único rol del stack con esta acción, verificado por test) | Entrenar, desplegar, escribir en S3 |

---

## 3. Recursos fuera de CloudFormation

| Recurso | Quién lo crea | Quién lo borra |
|---|---|---|
| `ceca-prod-xception-pipeline` y sus ejecuciones | `pipelines/run_pipeline.py` (upsert) | `destroy_all_resources.py` (paso 2) |
| Versiones del Model Package | El paso `RegisterModel` del pipeline | `destroy_all_resources.py` (paso 3); sin esto falla el borrado del grupo |
| Parámetro `/ceca-prod/reviewer-email` | A mano (`aws ssm put-parameter`), antes de `cdk deploy`; CDK solo lo referencia | `destroy_all_resources.py` (barrido, por nombre exacto) |
| Endpoint, `epc-v<N>`, `model-v<N>` | `ceca-prod-model-deployer-fn` o `deploy_approved_model.py` | `destroy_all_resources.py` (paso 1) |
| Trial components, contextos y acciones de linaje | SageMaker, de forma automática | `destroy_all_resources.py` (barrido) |
| Training y processing jobs | El pipeline | No se pueden borrar (historial inmutable, sin costo) |
| Log groups de los custom resources de CDK | Lambdas internas de CDK | `destroy_all_resources.py` (barrido) |
| Security groups NFS del dominio de Studio (`security-group-for-{inbound,outbound}-nfs-<domain_id>`) | SageMaker, incluso con `HomeEfsFileSystemCreation=Disabled` | `destroy_all_resources.py` (barrido, por nombre exacto) |
| Métricas propias `ceca-prod/ClinicalAssistant` | La Lambda orquestadora (EMF) | No se pueden borrar; dejan de cobrarse cuando no reciben datos y expiran solas (15 meses) |
| Apps y spaces de Studio | El usuario al abrir Studio | `destroy_all_resources.py` antes de `cdk destroy` (si existen, CloudFormation no puede borrar el dominio) |

---

## 4. Lecciones de la ejecución real

Cada punto lo descubrió una prueba contra AWS y está cubierto por un test o un cambio documentado.

1. **TF 2.12 ya no tiene imagen de inferencia en el SDK.** Se migró todo a 2.14.1, que aún usa Keras 2.
2. **`ModelCheckpoint` de Keras 2.14 falla con `.keras`**, porque le pasa `options` a `model.save`. Se reemplazó por un callback propio. Se detectó en el e2e local con TF 2.14.1, antes de gastar GPU.
3. **Actualizar scikit-learn o numpy dentro del contenedor SKLearn 1.2-1 rompe scipy.** Se usa la sklearn 1.2.1 nativa más `imbalanced-learn==0.10.1`, y se verificó que el split no cambia.
4. **`RegisterModel` llama a `CreateModelPackageGroup` aunque el grupo exista.** El permiso se acotó a ese grupo, y el registro se reintentó con `RetryPipelineExecution` sin reentrenar.
5. **Los temas denegados del guardrail deben ser afirmativos.** Una definición por exclusión ("todo lo que no sea citología") no bloqueó nada.
6. **Evaluar varias piezas a la vez diluye el guardrail.** Con la instrucción del informe y la pregunta juntas en `guardContent`, "hamburguesa" y "receta médica" dejaron de bloquearse (verificado con `ApplyGuardrail`).
7. **Los temas clínicos en la salida dan falsos positivos.** Una explicación legítima de morfología que menciona "HSIL" o "carcinoma" se bloqueaba a veces. Los temas clínicos son solo de entrada (guardrail v3).
8. **El filtrado de eventos de DynamoDB no admite operadores numéricos**, porque los números llegan como strings. Con `>= 5` el contador llegó a 5 y la Lambda nunca se invocó. El filtro pasó a ser exacto y el umbral lo evalúa la Lambda.
9. **La familia Claude 5.x no está habilitada en la cuenta** (`AccessDeniedException`). Se usa Claude Sonnet 4.6, que se puede cambiar con `BEDROCK_MODEL_ID`.
10. **El Quick Setup de Studio crea 10 recursos**, no solo el dominio: 5 roles (uno con `AmazonSageMakerFullAccess`, que puede aprobar cualquier modelo), 2 políticas, un bucket y 2 security groups. Se reemplazó por un dominio en CDK sin EFS y con un rol de aprobador mínimo, y los 10 recursos se borraron por nombre exacto (la cuenta tiene recursos de otro proyecto con nombres parecidos).
11. **Studio emite `Model Package State Change` también por cambios de metadatos.** Al abrir la v1 (ya `Approved`), Studio guardó su Model Card (`UpdateModelPackage` solo con `modelCard`, según CloudTrail); el evento llegó con `ModelApprovalStatus=Approved` y la Lambda recreó el endpoint que se había borrado para ahorrar costo, sin que nadie aprobara nada. El evento no trae el estado anterior, así que la Lambda ahora guarda cada aprobación desplegada en `ceca-prod-model-deployments-tbl` (las versiones de Model Package no admiten tags) y solo despliega en la transición. Verificado reenviando el mismo evento: `skipped`.
12. **Límite de 29 s de la integración de API Gateway.** La Lambda tiene 28 s de timeout y el cliente de Bedrock 22 s sin reintentos. En REST API el límite puede ampliarse por solicitud de cuota; en HTTP API es fijo.
13. **HTTP API → REST API.** La primera versión usaba HTTP API (más barata y simple). Se migró a REST API porque es la que admite **AWS WAF** directamente, además de usage plans, validación de requests y endpoints privados. Cambió el formato del evento de la Lambda (`httpMethod` y `resource` en lugar de `requestContext.http.method` y `rawPath`) y la URL pasó a incluir el stage (`/v1`). Las rutas inexistentes ahora las rechaza API Gateway con 403 antes de invocar la Lambda.
14. **Quitar una ruta de la REST API no la saca del stage en el mismo `cdk deploy`.** Al eliminar `POST /upload-url` (el médico no sube imágenes; solo usa las del laboratorio), CloudFormation creó el nuevo *deployment* antes de borrar el método, así que el stage `v1` siguió exponiendo la ruta y, sin permiso de invocación, respondía 500. Se corrige republicando el stage (`aws apigateway create-deployment --rest-api-id <id> --stage-name v1`) y se verifica con `get-export`. Al agregar rutas no pasa: solo al quitarlas.

---

## 5. Limitaciones y trabajo futuro

- **Variabilidad entre entrenamientos:** el recall de Koilocytotic osciló entre 0.68 y 0.80, y el de Dyskeratotic entre 0.85 y 0.94. Con ~80 células por clase en test, ±0.05 equivale a ~4 células. Antes de usarlo clínicamente harían falta más datos de test, intervalos de confianza y varias semillas.
- **Comparabilidad entre versiones:** las imágenes validadas (`feedback_*`) desplazan a sus originales en la deduplicación y cambian el split. Para comparar versiones de forma estricta hace falta un **set de test congelado** e independiente del reentrenamiento.
- **Probabilidades sin calibrar:** son puntajes del modelo y el asistente lo advierte.
- **Alcance del modelo:** clasifica células recortadas; no evalúa la lámina completa ni células glandulares.
- **No implementados en la demo, previstos para producción:**
  - Cifrado con KMS (claves del cliente).
  - Secrets Manager.
  - Autenticación en la API (Cognito o IAM).
  - Ingesta desde el LIS/PACS (DataSync / Transfer Family / Storage Gateway).
  - SageMaker Model Monitor para detectar drift.
- **Costo fijo:** el endpoint real-time cobra por hora. Se descartó Serverless Inference porque el arranque en frío (10–30 s) más Bedrock superaría el límite de 29 s, y porque no admite blue/green.
