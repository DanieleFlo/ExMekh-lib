# Cache dei risultati dei tool

Questa cache permette di rileggere e cercare i risultati delle chiamate anche
quando la cronologia di una skill viene compattata. Non evita nuove esecuzioni:
chiamare nuovamente un tool esegue nuovamente la sua funzione. Per gli ID generati
dal tokenizer vedi [Tokenizer-based IDs](08-tokenizer-ids.md); per la cronologia
vedi [DeepAgent & Hierarchical Execution](05-deep-agent-and-execution.md).

`NodeRuntime` decide quali risultati salvare: tool ordinari e risultati finali
delle deep skill, oltre ai messaggi di steering inseriti a `depth > 0`.
Le istruzioni delle skill e dell'exit tool rimangono nella cronologia. Il runtime
riceve una `NodeCache` dalla configurazione al primo salvataggio e la riutilizza;
la ricrea se la sessione viene chiusa. L'esecutore non accede allo storage.

## Responsabilità

- `CacheManager` espone l'accesso alle sessioni condivise.
- `SessionPool` identifica una sessione con processo, identità del tokenizer,
  fingerprint del vocabolario e directory assoluta. La creazione è sincronizzata.
- `SessionCache` possiede directory temporanea, lock, contatore e stato dei nodi.
  Chiuderla invalida le viste e rimuove i suoi file.
- `NodeCache` limita letture, scritture e stato a un nodo.
- `ToolCallStore` implementa un solo formato di lettura e scrittura atomica.
- `ToolCallRecord` contiene metadati e una copia JSON dei dati ricevuti.
  `ToolCallData` è un alias di compatibilità dello stesso modello.
  Per output testuali grandi, `external_output` contiene i riferimenti ai file e
  `result` è `null`; il testo originale non viene duplicato nel record. Vedi
  [Output testuali grandi](16-large-tool-outputs.md).

## Primo esempio: salvare, leggere e cercare

Questo esempio è autonomo: non richiede un provider, una chiamata al modello o
il download di un tokenizer. La sessione elimina i propri file all'uscita dal
blocco `with`.

```python
from pathlib import Path

from exmekh_lib.capabilities.tools.search_tool_outputs.tool_call_search import (
    ToolCallSearch,
)
from exmekh_lib.core.cache import SessionCache, ToolCallRecord

with SessionCache(Path(".exmekh_lib/examples")) as session:
    cache = session.node("analysis")
    cache.store(
        ToolCallRecord(
            name="read_file",
            id="output-001",
            tool_call_id="call-001",
            args={"path": "README.md"},
            result={"text": "Project documentation"},
            skill_path="/review",
        )
    )

    record = cache.get("output-001")
    assert record is not None
    assert record.result == {"text": "Project documentation"}

    search = ToolCallSearch(cache)
    page = search.search(query="documentation", skill_path="/review", limit=10)
    assert page["total"] == 1
    assert page["next_offset"] is None
    assert session.node("another-node").get_all() == []
```

`get()` restituisce `None` per un record assente; `get_all()` e `list_ids()`
elencano i record validi ordinati per ID. `set_state()`, `get_state()`,
`has_state()` e `delete_state()` gestiscono invece stato Python in memoria,
isolato per nodo: questo stato non viene serializzato nei record.

## Sessione, directory e durata dei dati

Il layout predefinito del tokenizer e della cache runtime è:

```text
.exmekh_lib/tokenizers/<identity-hash>/
    vocabulary.json
    temp/session-<unique-suffix>/
        counter.json
        tool_calls/<encoded-node-id>/<encoded-record-id>.json
```

Il vocabolario è riutilizzabile fra processi; la directory `session-*` è
temporanea. `provider.get_session()` restituisce la sessione del tokenizer e può
inizializzarne il vocabolario al primo accesso. Due provider condividono la
sessione solo se coincidono processo, identità, fingerprint e directory risolta.

Ogni `NodeRuntime` genera un ID con nome HDS e UUID: due nodi con lo stesso HDS
non condividono i risultati. Le successive `run()` dello stesso runtime
mantengono la cache anche con `persistent_history=False`, che azzera soltanto
lo stato conversazionale. Una nuova `Node.initialize()` crea un nuovo runtime
e un nuovo ID; i dati precedenti restano nella sessione fino alla sua chiusura.

`SessionCache.close()` elimina i file e invalida le viste `NodeCache` esistenti.
`CacheManager.close_all()` chiude le sessioni gestite dal pool, anche quelle dei
tokenizer; non chiude le sessioni costruite direttamente come nell'esempio.
Il runtime acquisisce una nuova vista al salvataggio successivo se la precedente
è stata chiusa. La pulizia automatica alla normale uscita del processo non è
garantita in caso di terminazione forzata: i vecchi file non vengono ripresi
come sessione attiva.

## Identificatori e dati

| Campo JSON | Significato |
| --- | --- |
| `name` | Nome del tool o della deep skill, oppure `steering_message` per uno steering salvato. |
| `type` | `Tool`, `DeepSkill` o `UserMessage` per steering salvati; i record precedenti senza campo usano `Tool`. |
| `id` | Chiave del record nello storage del nodo. |
| `tool_call_id` | ID della chiamata del provider, oppure `null` per record manuali e steering salvati. |
| `args` | Copia JSON degli argomenti. |
| `result` | Risultato della funzione convertito in JSON, prima della formattazione XML. |
| `skill_path` | Percorso logico della skill; `/` indica lo scope radice. |
| `thinking` | Testo esposto dal provider nel turno della chiamata, oppure `null`. |
| `execution` | Metadati opzionali del lavoro gestito: stato, tempi, call ID e ID dell'output. Assente nei record precedenti. |
| `used_tools` | Riferimenti agli output della skill e delle discendenti, inclusi gli steering salvati, con solo `name` e `id`. Conservati nell'header XML anche alla rilettura; assenti nei record precedenti e nei tool ordinari. |
| `user_message` | Contenuto ordinato dello steering o del messaggio associato a un risultato multimodale, con testo, immagini PNG e file codificati in base64. Assente quando non serve ripristinare un messaggio. |

Nel runtime `id` corrisponde all'ID dell'header XML, quando disponibile; altrimenti
è un UUID. `tool_call_id` conserva l'ID del tool ordinario o della chiamata che
ha aperto la deep skill. Riutilizzare una
call ID non sovrascrive quindi i risultati precedenti. Chiamare direttamente
`store` con lo stesso ID di record sostituisce invece quel record atomicamente.

La distinzione è rilevante per `record_call()`: se non si passa `id`, questo
helper usa la call ID del provider come ID del record. Chiamate manuali ripetute
con la stessa call ID possono quindi sostituire il record. La generazione di
un ID distinto per ciascun risultato appartiene al runtime.

`skill_path` è il percorso logico della skill al momento della chiamata, non la
directory di lavoro del filesystem. Quando un exit tool chiude una deep skill,
il record usa nome, call ID, argomenti e thinking della chiamata che l'ha aperta;
il risultato completo dell'exit tool rimane in `result`. Anche gli argomenti
vengono copiati prima dell'esecuzione.

Gli ID dei nodi e dei record sono dati opachi: vengono codificati quando non sono
nomi portabili. La codifica evita traversal, nomi riservati di Windows e collisioni
dovute a maiuscole o sostituzione di caratteri. I vecchi filename dei record sono
ancora leggibili, verificando l'ID completo nel JSON; i vecchi record senza path
usano `/`. Gli elenchi escludono file corrotti o incoerenti.

Oggetti non JSON vengono rappresentati con `repr`, valori non finiti con stringhe
e cicli con `<circular reference>`. Gli output ordinari non ricostruiscono oggetti
Python. Il campo dedicato `user_message` permette invece di ripristinare immagini
e documenti al momento della rilettura di uno steering o di un risultato
multimodale. Per gli steering, `result` conserva il testo e le descrizioni
degli allegati per ricerca e anteprima.

## Tool di memoria del runtime

Ogni `NodeRuntime` espone normalmente tre tool in root e in tutte le skill.
Con `Node(..., default_capabilities=DefaultCapabilities(...))`, si possono
includere, escludere o sovrascrivere singolarmente tramite i nomi seguenti:

- `get_execution_history(start_position=None, limit=20)` restituisce XML
  navigabile con nome, call ID e posizione delle capability chiamate, oltre agli
  steering salvati come `steering_message` con il loro output ID. Senza
  `start_position` mostra un'overview composta dal primo 25% e dall'ultimo 75%
  delle chiamate ammesse dal limite, indicando l'intervallo omesso. Con una
  posizione 1-based mostra invece una pagina contigua e i cursori
  `previous-position` e `next-position` disponibili. `limit` accetta valori fra
  2 e 100; `saved-output-id` appare solo se il relativo record è ancora leggibile.
- `search_tool_outputs(query="", tool_name=None, skill_path=None,
  offset=0, limit=20)` cerca gli output salvati e quelli presenti nel runtime,
  compresi lavori in background e risultati con `cache_result=False`.
  Restituisce XML paginato con anteprime di massimo 240 token del modello,
  includendo l'eventuale suffisso `…` nel limite.
- `read_tool_output(output_id, cursor=None, summary_mode="none")` restituisce un `XmlHeader` con nome, tipo,
  ID, argomenti e `response-type`, seguito dallo stato o dall'output disponibile.
  Legge anche i lavori attivi e gli output temporanei. Un ID assente produce XML con
  `found=false`, senza interrompere l'agente. `summary_mode="brief"` o `"detailed"`
  riassume il corpo da 300 token in su senza cambiare il record, i tempi o gli
  allegati; il default `"none"` conserva la lettura integrale. Vedi
  [Riassunti delle letture](13-tool-executions.md#riassunti-delle-letture).

Gli steering consegnati dentro una skill hanno un ID canonico distinto e sono
recuperabili dopo la compattazione tramite `read_tool_output`, anche da un turno
successivo dello stesso runtime. Alla rilettura il risultato contiene
`<type>UserMessage</type>` e `<response-type>final</response-type>`; le immagini e
i documenti vengono ripassati al provider con il contenuto misto originale.
L'ID resta nei `used-tools` della skill e delle sue antenate. Gli steering
consegnati in root restano soltanto nella history ordinaria.
Vedi [Steering esterno](13-tool-executions.md#steering-esterno).

Il runtime espone inoltre `control_tool_execution` per attesa e annullamento.
Vedi [Esecuzioni dei tool](13-tool-executions.md) per stati, cursori, consegna
automatica e durata della vista in memoria.

La ricerca usa la radice XML `<tool-outputs>`. Ogni `<record>` conserva nome,
`type` (`Tool`, `DeepSkill` o `UserMessage`), ID canonico e `skill-path`, e aggiunge
`response-type`, `status` e `storage` (`saved` o `runtime`). Per i lavori gestiti
include la call ID originaria e i tempi. `response-type` distingue `running`,
`partial`, `final`, `failed` e `cancelled`. Un vecchio record `running` senza
un'esecuzione nel runtime è `unavailable`, con risposta `failed`.

La vista corrente prevale sulla copia salvata con lo stesso ID, senza duplicati.
Il limite delle anteprime è `RUNTIME.memory_preview_tokens` (240), che sostituisce
`memory_preview_limit`. Il tokenizer del provider esegue conteggio e troncamento;
un'istanza standalone di `HarnessMemoryTools` deve ricevere `provider` oppure
`tokenizer` per eseguire la ricerca. Gli output salvati conservano il testo
completo, indipendentemente dalla lunghezza dell'anteprima.
`provider` e `tokenizer` sono alternativi: passarli entrambi è un errore di
configurazione. Il budget condiviso `TokenTextBudget` verifica anche il conteggio
del testo dopo l'aggiunta del suffisso e rifiuta prefissi alterati o fuori limite
restituiti da un tokenizer personalizzato.

Le anteprime mostrano i dati parziali già filtrati, il risultato o l'errore utile;
la ricerca non conferma la consegna del risultato finale e non salva gli output
temporanei. I filtri e la paginazione si applicano all'insieme delle due fonti.

I tool predefiniti non salvano le proprie risposte. I nomi attivi non
possono essere riutilizzati dalle capability applicative senza un override
esplicito. Escluderli li nasconde al modello ma non disattiva la registrazione
interna della cronologia o la cache. La history vive quanto
il runtime, anche con `persistent_history=False`; dopo la chiusura della sessione
le vecchie chiamate restano elencate ma gli ID non più recuperabili vengono omessi.

I risultati strutturati letti sono presentati come `<tool-result>` XML, usando
lo stesso renderer delle risposte immediate e in background. La cache conserva
i valori JSON originali; la conversione avviene soltanto nella presentazione.
Vedi [il formato delle risposte](13-tool-executions.md#formato-delle-risposte).

Gli argomenti nell'header hanno un nodo per parametro. Le stringhe sono testo,
mentre numeri, booleani, `null`, liste e oggetti usano JSON compatto. La lettura
di una deep skill mostra come contenuto il suo testo finale.
La selezione di output salvati in `exit_agent` usa gli stessi contenuti,
limitati all'invocazione della skill corrente; vedi
[Exit Tool Items](10-exit-tool-items.md).

## Ricerca programmatica e archivi separati

`ToolCallSearch(node_cache).as_tool()` crea `search_tool_outputs`, un tool
di sola lettura da registrare esplicitamente nell'integrazione che lo utilizza.
Accetta `query`, `tool_name`, `skill_path` esatto, `offset` e `limit` (1–100); restituisce
`records`, `total` e `next_offset`. Cerca solo nel nodo fornito, mai negli altri.

Con il solo `node_cache` cerca i record salvati. Il costruttore accetta anche
`execution_manager`, il gestore dello stesso nodo, per includere gli output
presenti in memoria. Il runtime dell'harness collega automaticamente entrambe
le fonti. Il precedente nome `search_saved_tool_outputs` va aggiornato anche
nei selettori e negli override di `DefaultCapabilities`.

| Parametro | Default | Comportamento |
| --- | --- | --- |
| `query` | `""` | Tutte le parole devono comparire nel record o nel testo dei file disponibili al nodo, senza distinzione fra maiuscole e minuscole. Vuota seleziona tutti i record. |
| `tool_name` | `None` | Corrispondenza esatta con il nome del tool o della skill. |
| `skill_path` | `None` | Corrispondenza esatta. `/` seleziona il livello principale, `/review` seleziona una skill. Omettere il filtro per cercare in tutte le skill del nodo. |
| `offset` | `0` | Numero intero non negativo di risultati da saltare. |
| `limit` | `20` | Dimensione della pagina, intero fra 1 e 100. |

`total` conta tutti i record corrispondenti prima della paginazione.
`next_offset` è `null` alla fine; altrimenti può essere passato alla chiamata
successiva. L'ordinamento è per ID, non cronologico. Ogni ricerca legge l'intero
archivio del nodo: non esiste un indice full-text e pagine successive non sono
uno snapshot stabile se nel frattempo vengono scritti nuovi record.

`ToolCallSearch.as_tool()` resta disponibile per integrazioni che lavorano su una
cache esplicita e restituisce il formato Python completo, distinto dall'XML dei
tool automatici. Creare
`provider.get_session().node("main")` non seleziona la cache di un nodo con HDS
`main`, il cui ID include un UUID. Gli esempi manuali usano un ID controllato
dall'applicazione proprio per rendere esplicito questo collegamento.

`ToolCallReader` e `ToolCallSaver` restano disponibili per archivi con directory
esplicita. La costruzione tramite identità del tokenizer risolve un archivio
separato: non seleziona automaticamente una sessione o un nodo attivo.

Per conservare un risultato oltre la durata di una sessione, salvarlo in una
directory esplicita gestita dall'applicazione:

```python
from pathlib import Path

from exmekh_lib.core.tool_calls import ToolCallReader, ToolCallSaver

archive = Path(".exmekh_lib/saved-outputs")
saver = ToolCallSaver(directory=archive)
saver.record(
    name="summarize",
    id="report-001",
    args={"topic": "cache"},
    result={"summary": "Node-scoped tool outputs"},
    skill_path="/review",
)

reader = ToolCallReader(directory=archive)
assert reader.get("report-001").result["summary"] == "Node-scoped tool outputs"
assert reader.read("missing") is None
```

`reader.get()` solleva `FileNotFoundError` se il record non esiste o non è valido;
`read()` restituisce `None`. Gli archivi espliciti non vengono rimossi da
`CacheManager.close_all()`. Per esportare record già presenti si può passare
ciascun `ToolCallRecord` a `saver.save(record)`.

## Errori e concorrenza

Gli errori di salvataggio risalgono al chiamante. Il runtime applica prima la
risposta alla cronologia, mantenendola coerente con un tool già eseguito, ed
emette comunque l'evento di fine. Non riesegue automaticamente il tool.

Il lock della sessione coordina storage, contatore e chiusura. Dopo un errore di
scrittura del contatore l'ID prenotato resta consumato, per non riutilizzarlo se
la sostituzione del file era già avvenuta. Queste garanzie non rendono concorrente
l'esecuzione di più `run` sullo stesso `NodeRuntime`.

| Situazione | Effetto |
| --- | --- |
| Un lavoro gestito o un suo hook solleva un'eccezione | Stato `failed` e diagnostica leggibili; la cache conserva il fallimento se il tool consente il salvataggio. Un risultato valido che segnala un esito negativo resta `completed`. |
| Un tool sincrono o un suo hook solleva un'eccezione | Il runtime restituisce un output `failed` con diagnostica e suggerimenti; salvataggio secondo la policy del tool. Gli errori di binding restano distinti dagli errori interni. |
| Lo storage fallisce dopo l'esecuzione | La risposta è già applicata alla cronologia; la funzione può avere già prodotto effetti esterni. |
| Un record non è leggibile o è incoerente | Viene escluso dalla lettura e dagli elenchi. |
| Una vista appartiene a una sessione chiusa | Le operazioni sulla vista sollevano `RuntimeError`. |

L'evento `TOOL_END`, quando lo streaming è attivo, segnala il ritorno della
chiamata anche in caso di errore o risposta `running`; non è da solo una
conferma di completamento del lavoro o di salvataggio.


## Thinking del turno di chiamata

`thinking` contiene il testo restituito dal provider nella risposta che ha
chiamato il tool. Per una deep skill è il thinking del turno che l'ha aperta.
Non viene normalizzato o sostituito con il thinking della risposta finale. Più
tool call nello stesso turno condividono quel testo.
Il valore è `null` quando il provider non lo espone; i vecchi record senza
questo campo vengono letti con `thinking=None`.

## Verifica

Per verificare storage, isolamento, serializzazione e ricerca senza un modello:

```shell
uv run pytest tests/core/cache tests/core/tool_calls -q
```

Per includere l'integrazione con il runtime e i tokenizer:

```shell
uv run pytest tests/core/agents/node tests/core/tokenizers -q
```

I batch misti di skill e tool hanno limitazioni note nella continuazione della
cronologia; vedi [la guida al runtime](05-deep-agent-and-execution.md#6-runtime-and-saved-tool-outputs).

I test live dedicati si eseguono con:

```shell
uv run pytest --run-live tests/live/test_tool_cache_live.py -v
```

Usano `BASE_URL`, `API_KEY` e `EXMEKH_LIB_LIVE_MODEL`, come gli altri test live, e l'API
Responses. Coprono streaming e non streaming, tool ordinari, deep skill,
path annidati, rilettura del JSON, thinking del turno esatto e isolamento
tra nodi. I test del tool ordinario richiedono un backend che restituisca
thinking non vuoto; gli altri verificano la corrispondenza esatta anche quando
il provider restituisce `null`. Il vocabolario degli ID è locale al test:
le chiamate al modello sono reali e non servono download del tokenizer.
