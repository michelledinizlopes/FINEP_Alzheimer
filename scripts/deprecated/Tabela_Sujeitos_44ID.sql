-- Table: 44_ID.sujeitos

-- DROP TABLE IF EXISTS "44_ID".sujeitos;

CREATE TABLE IF NOT EXISTS "44_ID".sujeitos
(
    id integer NOT NULL DEFAULT nextval('"44_ID".sujeitos_id_seq'::regclass),
    sujeito character(10) COLLATE pg_catalog."default" NOT NULL,
    status character(10) COLLATE pg_catalog."default" NOT NULL,
    dias integer NOT NULL,
    exame character(5) COLLATE pg_catalog."default" NOT NULL,
    arquivo text COLLATE pg_catalog."default" NOT NULL,
    CONSTRAINT sujeitos_pkey PRIMARY KEY (id)
)

TABLESPACE pg_default;

ALTER TABLE IF EXISTS "44_ID".sujeitos
    OWNER to postgres;