package engine

// Event is one transaction as it appears in the log. Labels are never part
// of it. Offset is the record's position in the log (the Kafka offset), which
// is the order the engine processes and the order the backfill replays.
type Event struct {
	Offset      int64   `json:"offset"`
	TxnID       string  `json:"txn_id"`
	EventTime   int64   `json:"event_time"`
	CardID      *string `json:"card_id"`
	DeviceID    *string `json:"device_id"`
	EmailDomain *string `json:"email_domain"`
	AmountMilli int64   `json:"amount_milli"`
	ProductCode int64   `json:"product_code"`
}

func (e *Event) entity(name string) *string {
	switch name {
	case "card_id":
		return e.CardID
	case "device_id":
		return e.DeviceID
	case "email_domain":
		return e.EmailDomain
	}
	return nil
}

func floorDiv(a, b int64) int64 {
	q := a / b
	if (a%b != 0) && ((a < 0) != (b < 0)) {
		q--
	}
	return q
}
